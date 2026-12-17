"""
MG-sLSTM: patch-based sLSTM forecaster.

Adapted from the P-sLSTM model (patching + channel independence around a stack
of sLSTM blocks). Modified 2026 by Aathira for MG-sLSTM.

Each input channel is processed independently: the look-back window is split
into non-overlapping patches, each patch is linearly embedded, the patch
sequence is passed through a stack of MG-sLSTM blocks, and a linear head maps
the flattened patch representations to the forecast horizon.

The modified recurrent cell (coupled input/forget gate, tanh output gate) is
implemented in the CUDA kernel
models/xlstm/blocks/slstm/src/cuda/slstm_pointwise.cu.

Note: sub-module attribute names (embedding, xlstm_stack, projection) are kept
unchanged so that checkpoints trained with the earlier code still load.
"""
import torch.nn as nn
from einops import rearrange

from .xlstm.xlstm_block_stack import xLSTMBlockStack, xLSTMBlockStackConfig
from .xlstm.blocks.slstm.block import sLSTMBlockConfig
from .xlstm.blocks.slstm.layer import sLSTMLayerConfig
from .xlstm.components.feedforward import FeedForwardConfig


class Model(nn.Module):

    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.channel = configs.channel
        self.embedding_dim = configs.embedding_dim
        self.patch_size = configs.patch_size  # patch length
        self.stride = configs.stride          # patch stride
        self.patch_num = (configs.seq_len - self.patch_size) // self.stride + 1

        # Stack of MG-sLSTM blocks (every block is an sLSTM block)
        cfg = xLSTMBlockStackConfig(
            slstm_block=sLSTMBlockConfig(
                slstm=sLSTMLayerConfig(num_heads=configs.num_heads,
                                       conv1d_kernel_size=configs.conv1d_kernel_size,
                                       bias_init="powerlaw_blockdependent"),
                feedforward=FeedForwardConfig(proj_factor=1.3, act_fn="gelu"),
            ),
            context_length=self.seq_len,
            num_blocks=configs.num_blocks,
            embedding_dim=configs.embedding_dim,
            slstm_at="all",
        )

        self.embedding = nn.Linear(self.patch_size, self.embedding_dim)
        self.xlstm_stack = xLSTMBlockStack(cfg)
        self.projection = nn.Linear(self.embedding_dim * self.patch_num, self.pred_len)

    def forward(self, x):
        # x: [B, L, C]
        B, L, C = x.shape

        x = rearrange(x, 'b l c -> (b c) l')                                # [B*C, L]
        x = x.unfold(dimension=-1, size=self.patch_size, step=self.stride)  # [B*C, N, P]
        x = self.embedding(x)                                              # [B*C, N, D]
        x = self.xlstm_stack(x)                                            # [B*C, N, D]
        x = x.flatten(1)                                                   # [B*C, N*D]
        x = self.projection(x)                                             # [B*C, pred_len]
        x = rearrange(x, '(b c) l -> b l c', b=B, c=C)                      # [B, pred_len, C]
        return x
