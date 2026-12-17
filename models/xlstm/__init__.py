# Copyright (c) NXAI GmbH and its affiliates 2024
# Modified 2026 by Aathira for MG-sLSTM.
# sLSTM-only subset of the xLSTM library (NXAI GmbH, v1.0.4), used by MG-sLSTM.
# The mLSTM blocks and the language-model head of the original library are not needed and were removed.
from .blocks.slstm.block import sLSTMBlock, sLSTMBlockConfig
from .blocks.slstm.layer import sLSTMLayer, sLSTMLayerConfig
from .components.feedforward import FeedForwardConfig, GatedFeedForward
from .xlstm_block_stack import xLSTMBlockStack, xLSTMBlockStackConfig
