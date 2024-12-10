# (c) 2023 Sormannilab and Aubin Ramon
#
# AbNatiV model, Pytorch version
#
# ============================================================================

import os
from typing import Tuple
import math
import pickle
import numpy as np
import pandas as pd
from collections import defaultdict
import logging
from datetime import datetime
from einops import rearrange

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(message)s')

from .vq import VectorQuantize
from .utils import find_optimal_cnn1d_padding, find_out_padding_cnn1d_transpose

import torch
from torch import nn 
from torch.nn import functional as F

from .alignment.aho_consensus import (
    cdr1_aho_indices,
    cdr2_aho_indices,
    cdr3_aho_indices,
    fr_aho_indices,
)

import pytorch_lightning as pl
from einops.layers.torch import Rearrange

# Perform real-time analysis during each validation epoch.
# Save the following metrics and scores:
# 1. Validation scores in 'val_scores.csv'
# 2. PSSM scores in 'pssm_scores.csv'
# 3. Accuracy, Loss, reconstruction error, and perplexity in a pickle file
# Additionally, plot the following:
# - Receiver Operating Characteristic (ROC) curves
# - Area Under the Curve (AUC) scores
from .analysis_functions import calculate_pssm_aucs, get_abnativ_scores_per_batch, evaluate_pssm, evaluate_portion_score

class PositionalEncoding(nn.Module):
    def __init__(self, d_embedding, max_len):
        super(PositionalEncoding, self).__init__()

        position = torch.arange(max_len).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_embedding, 2) * (-math.log(10000.0) / d_embedding))
        pe = torch.zeros(max_len, d_embedding)

        # apply sin to even indices in the array; 2i
        pe[:, 0::2] = torch.sin(position * div_term)

        # apply cos to odd indices in the array; 2i+1
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer('pe', pe)

    def forward(self, x) -> torch.Tensor:
        """
        Args:
            x: Tensor, shape [batch_size, input_seq_len, d_embedding]
        """
        x = x + self.pe[:x.size(1)]
        return x


class AdaptiveLayerNorm(nn.Module):
    """
    Implements adaptive layer normalisation similar to AlphaFold3 (algorithm 26),
    which performs layer normalisation on the primary tensor conditional on the
    secondary tensor.

    The key difference with the AlphaFold implementation is that the secondary tensor is
    aggregated via a mean over the token dimension before projecting, to allow for different
    numbers of tokens in the primary and secondary tensors.
    """

    def __init__(self, embed_dim: int):
        """
        :param embed_dim: The number of features in the input tensors.
        """
        super().__init__()

        self.ln_no_affine = nn.LayerNorm(embed_dim, elementwise_affine=False)
        self.ln_no_bias = nn.LayerNorm(embed_dim, bias=False)

        self.linear_s = nn.Linear(embed_dim, embed_dim)
        self.linear_no_bias_s = nn.Linear(embed_dim, embed_dim, bias=False)

        self.sigmoid = nn.Sigmoid()

    def forward(self, a: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """
        :param a: The input tensor to apply layer norm on.
        :param s: A secondary tensor for adaptively modulating the normalization. It is assumed that the
            token dimension of this tensor is the second-to-last dimension.
        :return: The normalized tensor.
        """

        a = self.ln_no_affine(a)
        s = torch.mean(s, dim=-2, keepdim=True)
        s = self.ln_no_bias(s)
        a = self.sigmoid(self.linear_s(s)) * a + self.linear_no_bias_s(s)

        return a


class GatedCrossAttention(nn.Module):
    """
    Cross-attention layer for heavy/light chain embedding interactions. This layer uses
    an adaptive layer norm and a gating mechanism to modulate the attention weights obtained
    from the cross attention mechanism.
    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout_p: float = 0.1,
        gate_bias_value: float = 0.0,
    ):
        """
        :param embed_dim: The dimensionality of the input/output embeddings.
        :param num_heads: The number of attention heads to use. The embedding dimension :code:`embed_dim`
            must be divisible by this number.
        :param dropout_p: The dropout probability for the attention weights.
        :param gate_bias_value: The initialisation value for the gate bias. This can be initialised to a
            large negative value to prevent any cross-attention modulation at the start of training.
        """

        super().__init__()

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout_p = dropout_p

        self.layer_norm_heavy = AdaptiveLayerNorm(embed_dim)
        self.layer_norm_light = AdaptiveLayerNorm(embed_dim)

        self.q_heavy = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_light = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_light = nn.Linear(embed_dim, embed_dim, bias=False)

        self.q_light = nn.Linear(embed_dim, embed_dim, bias=False)
        self.k_heavy = nn.Linear(embed_dim, embed_dim, bias=False)
        self.v_heavy = nn.Linear(embed_dim, embed_dim, bias=False)

        self.linear_g_heavy = nn.Linear(embed_dim, embed_dim)
        self.linear_g_light = nn.Linear(embed_dim, embed_dim)

        self.linear_g_heavy.bias.data.fill_(gate_bias_value)
        self.linear_g_light.bias.data.fill_(gate_bias_value)

        self.sigmoid = nn.Sigmoid()

        self.output_heavy = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.Dropout(dropout_p)
        )
        self.output_light = nn.Sequential(
            nn.Linear(embed_dim, embed_dim), nn.Dropout(dropout_p)
        )

    def forward(
        self, heavy_repr: torch.Tensor, light_repr: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass on a pair of heavy and light chain embeddings.

        :param heavy_repr: :code:`(batch_size, vh_seq_len, embed_dim)` tensor of heavy chain embeddings.
        :param light_repr: :code:`(batch_size, vl_seq_len, embed_dim)` tensor of light chain embeddings.
        :return: Tuple of updated heavy and light chain embeddings, same shape as the inputs.
        """

        heavy_repr = self.layer_norm_heavy(heavy_repr, light_repr)
        light_repr = self.layer_norm_light(light_repr, heavy_repr)

        # Heavy to Light cross-attention
        q_heavy = rearrange(
            self.q_heavy(heavy_repr), "b i (h d) -> b h i d", h=self.num_heads
        )
        k_light = rearrange(
            self.k_light(light_repr), "b i (h d) -> b h i d", h=self.num_heads
        )
        v_light = rearrange(
            self.v_light(light_repr), "b i (h d) -> b h i d", h=self.num_heads
        )
        g_heavy = rearrange(
            self.sigmoid(self.linear_g_heavy(heavy_repr)),
            "b i (h d) -> b h i d",
            h=self.num_heads,
        )

        attn_output_heavy = (
            F.scaled_dot_product_attention(q_heavy, k_light, v_light) * g_heavy
        )
        attended_heavy = rearrange(attn_output_heavy, "b h i d -> b i (h d)")

        # Light to Heavy cross-attention
        q_light = rearrange(
            self.q_light(light_repr), "b i (h d) -> b h i d", h=self.num_heads
        )
        k_heavy = rearrange(
            self.k_heavy(heavy_repr), "b i (h d) -> b h i d", h=self.num_heads
        )
        v_heavy = rearrange(
            self.v_heavy(heavy_repr), "b i (h d) -> b h i d", h=self.num_heads
        )
        g_light = rearrange(
            self.sigmoid(self.linear_g_light(light_repr)),
            "b i (h d) -> b h i d",
            h=self.num_heads,
        )

        attn_output_light = (
            F.scaled_dot_product_attention(q_light, k_heavy, v_heavy) * g_light
        )
        attended_light = rearrange(attn_output_light, "b h i d -> b i (h d)")

        # Output projections
        updated_heavy = self.output_heavy(attended_heavy)
        updated_light = self.output_light(attended_light)

        return updated_heavy, updated_light
    


class MHAEncoderBlock(nn.Module):
  def __init__(self, d_embedding, num_heads, d_ff, dropout):
    super(MHAEncoderBlock, self).__init__()

    self.self_MHA = torch.nn.MultiheadAttention(d_embedding, num_heads, batch_first=True)

    self.MLperceptron = nn.Sequential(
            nn.Linear(d_embedding, d_ff),
            nn.Dropout(dropout),
            nn.ReLU(inplace=True),
            nn.Linear(d_ff, d_embedding))

    self.layernorm1 = nn.LayerNorm(d_embedding, eps=1e-6)
    self.layernorm2 = nn.LayerNorm(d_embedding, eps=1e-6)

    self.dropout = nn.Dropout(dropout)

  def forward(self, x) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Args:
      x: Tensor, shape [batch_size, l_red, d_embedding]
    """
    # Attention
    attn_output, attn_output_weights = self.self_MHA(x, x, x)  # (batch_size, l_red, d_embedding)
    x = x + self.dropout(attn_output)
    x = self.layernorm1(x)

    # MLP 
    linear_output = self.MLperceptron(x) 
    x = x + self.dropout(linear_output)
    x = self.layernorm2(x) # (batch_size, l_red, d_embedding) + residual 

    return x, attn_output_weights
  

class MHACrossEncoderBlock(nn.Module):
  '''CrossAttention Transformer Block'''
  def __init__(self, d_embedding, num_heads, d_ff, dropout, 
               gate_bias_value: float = -2.0):
    super(MHAEncoderBlock, self).__init__()

    self.cross_attention = GatedCrossAttention(
            embed_dim=d_embedding,
            num_heads=num_heads,
            dropout_p=dropout,
            gate_bias_value=gate_bias_value,
        )

    self.MLperceptron = nn.Sequential(
            nn.Linear(d_embedding, d_ff),
            nn.Dropout(dropout),
            nn.ReLU(inplace=True),
            nn.Linear(d_ff, d_embedding))

    self.layernorm1 = nn.LayerNorm(d_embedding, eps=1e-6)
    self.layernorm2 = nn.LayerNorm(d_embedding, eps=1e-6)

    self.dropout = nn.Dropout(dropout)

  def forward(self, vh_x, vl_x) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Args:
      vh_x: Tensor, shape [batch_size, l_red, d_embedding]
      vh_y: Tensor, shape [batch_size, l_red, d_embedding]
    """

    # Attention
    vh_output, vl_output = self.cross_attention(vh_x, vl_x)  # (batch_size, l_red, d_embedding)
    vh_x = self.layernorm1(vh_x + self.dropout(vh_output))
    vl_x = self.layernorm1(vl_output + self.dropout(vl_x))

    # MLP 
    vh_linear_output = self.MLperceptron(vh_x)
    vl_linear_output = self.MLperceptron(vl_x) 
    vh_x = self.layernorm2(vh_x + self.dropout(vh_linear_output))
    vl_x = self.layernorm2(vl_x + self.dropout(vl_linear_output)) # (batch_size, l_red, d_embedding) + residual 

    return vh_x, vl_x
    


class Encoder(nn.Module):
  def __init__(self, d_embedding, kernel, stride, num_heads, num_mha_layers, d_ff,
              length_seq, alphabet_size, dropout=0):
    super(Encoder, self).__init__()

    self.d_embedding = d_embedding
    self.num_mha_layers = num_mha_layers

    # CNN1d embedding
    self.l_red, self.padding = find_optimal_cnn1d_padding(L_in=length_seq, K=kernel, S=stride)
    self.cnn_embedding =  nn.Sequential(Rearrange('b l r -> b r l'),
                nn.Conv1d(alphabet_size, d_embedding, kernel_size=kernel, stride=stride, padding=self.padding),
                Rearrange('b r l -> b l r'))

    # Positional encoding
    self.en_pos_encoding = PositionalEncoding(d_embedding, max_len=self.l_red)
    self.en_dropout = nn.Dropout(dropout)

    # MHA blocks
    self.en_MHA_blocks = nn.ModuleList([MHAEncoderBlock(d_embedding, num_heads, d_ff, dropout)
                       for _ in range(num_mha_layers)])

  def forward(self, x) -> torch.Tensor: 
    """
    Args:
      x: Tensor, shape [batch_size, input_seq_len, alphabet_size]
    """
    # CNN1d Embedding
    h = self.cnn_embedding(x) # (batch_size, l_red, d_embedding)

    # Positional encoding
    h = self.en_pos_encoding(h) 
    h = self.en_dropout(h) 

    # MHA blocks
    for i, l in enumerate(self.en_MHA_blocks):
      h, attn_enc_weights = self.en_MHA_blocks[i](h) # (batch_size, l_red, d_embedding)
    
    return h
  

class PairedEncoder(nn.Module):
  '''A paired encoder module with cross-attention between two 
  transformers to capture cross-correlation between the heavy and light chain.
  
  The paired encoder does not CNN1 embed anymore. It takes as inputs the output
  of the individual encoders (so post CNN1)'''

  def __init__(self, d_embedding, num_heads, d_ff,
              heavy_encoder: Encoder, light_encoder: Encoder, 
              freeze_heavy: bool=False, freeze_light: bool=False, 
              dropout=0, gate_bias_value:float=-2.0):
    
    super(PairedEncoder, self).__init__()

    if heavy_encoder.num_mha_layers != light_encoder.num_mha_layers:
            raise ValueError(
                "Heavy and light networks must have the same number of layers."
            )
    
    self.num_layers = heavy_encoder.num_mha_layers
    self.heavy_network = heavy_encoder
    self.light_network = light_encoder

    if freeze_heavy:
       for param in self.heavy_network.parameters():
          param.requires_grad = False
    if freeze_light:
       for param in self.light_network.parameters():
          param.requires_grad = False

    # Projections before cross attention
    self.vh_pre_projections = nn.ModuleList(
        [
            nn.Linear(heavy_encoder.d_embedding, d_embedding, bias=False)
            for _ in range(self.num_layers)
        ]
    )
    self.vl_pre_projections = nn.ModuleList(
        [
            nn.Linear(light_encoder.d_embedding, d_embedding, bias=False)
            for _ in range(self.num_layers)
        ]
      )

    # MHA blocks
    self.cross_attention_blocks = nn.ModuleList([MHACrossEncoderBlock(d_embedding, num_heads, d_ff, dropout, gate_bias_value)
                       for _ in range(self.num_layers)])
    
    
    # Projections after cross attention
    self.vh_post_projections = nn.ModuleList(
        [
            nn.Linear(d_embedding, heavy_encoder.d_embedding, bias=False)
            for _ in range(self.num_layers)
        ]
    )
    self.vl_post_projections = nn.ModuleList(
        [
            nn.Linear(d_embedding, light_encoder.d_embedding, bias=False)
            for _ in range(self.num_layers)
        ]
    )

  def forward(self, vh_x, vl_x) -> torch.Tensor: 
    """
    Args:
      vh_x: Tensor, shape [batch_size, input_seq_len, alphabet_size] representing heavy sequence
      vl_x: Tensor, shape [batch_size, input_seq_len, alphabet_size] representing light sequence
    """

    # Positional encoding
    h = self.en_pos_encoding(h) 
    h = self.en_dropout(h) 

    # MHA blocks
    for i in range(self.num_layers):
        # Self-attention on each chain
        vh_repr = self.heavy_network.en_MHA_blocks[i](vh_x)
        vl_repr = self.light_network.en_MHA_blocks[i](vl_x)

        # Project to shared embedding space
        vh_repr_cross = self.vh_pre_projections[i](vh_repr)
        vl_repr_cross = self.vl_pre_projections[i](vl_repr)

        # Cross-attention between heavy and light representations
        vh_repr_cross, vl_repr_cross = self.cross_attention_blocks[i](
            vh_repr_cross, vl_repr_cross
        )

        # Project back to original embedding spaces, with residual connection
        vh_repr = vh_repr + self.vh_post_projections[i](vh_repr_cross)
        vl_repr = vl_repr + self.vl_post_projections[i](vl_repr_cross)
    
    return vh_repr, vl_repr


class Decoder(nn.Module):
  def __init__(self, d_embedding, kernel, stride, num_heads, num_mha_layers, d_ff,
                  length_seq, alphabet_size, dropout=0):
    super(Decoder, self).__init__()

    self.d_embedding = d_embedding
    self.num_mha_layers = num_mha_layers

    # Positional encoding
    self.l_red, self.padding = find_optimal_cnn1d_padding(L_in=length_seq, K=kernel, S=stride)
    self.de_pos_encoding = PositionalEncoding(d_embedding, max_len=self.l_red)
    self.de_dropout = nn.Dropout(dropout)

    # MHA blocks
    self.de_MHA_blocks = nn.ModuleList([MHAEncoderBlock(d_embedding, num_heads, d_ff, dropout)
                       for _ in range(num_mha_layers)])

    # Dense reconstruction
    self.dense_to_alphabet = nn.Linear(d_embedding, alphabet_size)
    self.dense_reconstruction = nn.Linear(alphabet_size*self.l_red, length_seq*alphabet_size)

    # CNN1d reconstruction
    self.out_pad = find_out_padding_cnn1d_transpose(L_obj=length_seq, L_in=self.l_red, K=kernel, S=stride, P=self.padding)
    self.cnn_reconstruction =  nn.Sequential(Rearrange('b l r -> b r l'),
                nn.ConvTranspose1d(d_embedding, alphabet_size, kernel_size=kernel, stride=stride, 
                              padding=self.padding, output_padding=self.out_pad),
                Rearrange('b r l -> b l r'))
    
  
  def forward(self, q) -> torch.Tensor:
    """
    Args:
      q: Tensor, shape [batch_size, l_red, d_embedding]
    """
    # Positional encoding
    z = self.de_pos_encoding(q) 
    z = self.de_dropout(z) 

    # MHA blocks
    for i, l in enumerate(self.de_MHA_blocks):
      z, attn_dec_weights = self.de_MHA_blocks[i](z) # (batch_size, l_red, d_embedding)
      
    # CNN reconstruction 
    z = self.cnn_reconstruction(z) # (batch_size, input_seq_len, alphabet_size)
    z_recon = F.softmax(z, dim=-1)

    return z_recon
  


class PairedDecoder(nn.Module):
  '''A paired decoder module with cross-attention between two 
  transformers to capture cross-correlation between the heavy and light chain.
  
  The paired decoder does not CNN1 embed anymore. It takes as inputs the output
  of the individual decoders (so post CNN1)'''

  def __init__(self, d_embedding, num_heads, d_ff,
              heavy_decoder: Decoder, light_decoder: Decoder, 
              freeze_heavy: bool=False, freeze_light: bool=False, 
              dropout=0, gate_bias_value:float=-2.0):
    
    super(PairedEncoder, self).__init__()

    if heavy_decoder.num_mha_layers != light_decoder.num_mha_layers:
            raise ValueError(
                "Heavy and light networks must have the same number of layers."
            )
    
    self.num_layers = heavy_decoder.num_mha_layers
    self.heavy_network = heavy_decoder
    self.light_network = light_decoder

    if freeze_heavy:
       for param in self.heavy_network.parameters():
          param.requires_grad = False
    if freeze_light:
       for param in self.light_network.parameters():
          param.requires_grad = False

    # Projections before cross attention
    self.vh_pre_projections = nn.ModuleList(
        [
            nn.Linear(heavy_decoder.d_embedding, d_embedding, bias=False)
            for _ in range(self.num_layers)
        ]
    )
    self.vl_pre_projections = nn.ModuleList(
        [
            nn.Linear(light_decoder.d_embedding, d_embedding, bias=False)
            for _ in range(self.num_layers)
        ]
      )

    # MHA blocks
    self.cross_attention_blocks = nn.ModuleList([MHACrossEncoderBlock(d_embedding, num_heads, d_ff, dropout, gate_bias_value)
                       for _ in range(self.num_layers)])
    
    
    # Projections after cross attention
    self.vh_post_projections = nn.ModuleList(
        [
            nn.Linear(d_embedding, heavy_decoder.d_embedding, bias=False)
            for _ in range(self.num_layers)
        ]
    )
    self.vl_post_projections = nn.ModuleList(
        [
            nn.Linear(d_embedding, light_decoder.d_embedding, bias=False)
            for _ in range(self.num_layers)
        ]
    )

  def forward(self, vh_x, vl_x) -> torch.Tensor: 
    """
    Args:
      vh_x: Tensor, shape [batch_size, input_seq_len, alphabet_size] representing heavy sequence
      vl_x: Tensor, shape [batch_size, input_seq_len, alphabet_size] representing light sequence
    """

    # Positional encoding
    h = self.en_pos_encoding(h) 
    h = self.en_dropout(h) 

    # MHA blocks
    for i in range(self.num_layers):
        # Self-attention on each chain
        vh_repr = self.heavy_network.en_MHA_blocks[i](vh_x)
        vl_repr = self.light_network.en_MHA_blocks[i](vl_x)

        # Project to shared embedding space
        vh_repr_cross = self.vh_pre_projections[i](vh_repr)
        vl_repr_cross = self.vl_pre_projections[i](vl_repr)

        # Cross-attention between heavy and light representations
        vh_repr_cross, vl_repr_cross = self.cross_attention_blocks[i](
            vh_repr_cross, vl_repr_cross
        )

        # Project back to original embedding spaces, with residual connection
        vh_repr = vh_repr + self.vh_post_projections[i](vh_repr_cross)
        vl_repr = vl_repr + self.vl_post_projections[i](vl_repr_cross)
    
    return vh_repr, vl_repr




class AbNatiV_Paired_Model(pl.LightningModule):
  def __init__(self, hparams: dict):
    super(AbNatiV_Paired_Model, self).__init__()

    # MODEL
    self.run_name = hparams["run_name"]

    # Paired encoder
    vh_encoder = Encoder(hparams['d_embedding'], hparams['kernel'], hparams['stride'], hparams['num_heads'], 
                            hparams['num_mha_layers'], hparams['d_ff'], hparams['length_seq'], 
                            hparams['alphabet_size'], dropout=hparams['drop'])
    
    vl_encoder = Encoder(hparams['d_embedding'], hparams['kernel'], hparams['stride'], hparams['num_heads'], 
                            hparams['num_mha_layers'], hparams['d_ff'], hparams['length_seq'], 
                            hparams['alphabet_size'], dropout=hparams['drop'])
  
    self.encoder = PairedEncoder(hparams['d_embedding_cross'],  hparams['num_heads_cross'], hparams['d_ff_cross'],
                                      vh_encoder, vl_encoder, hparams['freeze_heavy'], hparams['freeze_light'],
                                      hparams['drop'], hparams['gate_bias'])
    
    vh_ckpt = torch.load(hparams["pre_trained_vh_ckpt"], map_location=self.device)
    self.encoder.heavy_network.load_state_dict(vh_ckpt["state_dict"]["encoder"])

    vl_ckpt = torch.load(hparams["pre_trained_vl_ckpt"], map_location=self.device)
    self.encoder.light_network.load_state_dict(vl_ckpt["state_dict"]["encoder"])


    # Paired decoder
    vh_decoder = Decoder(hparams['d_embedding'], hparams['kernel'], hparams['stride'], hparams['num_heads'], 
                            hparams['num_mha_layers'], hparams['d_ff'], hparams['length_seq'], 
                            hparams['alphabet_size'], dropout=hparams['drop'])
    
    vl_decoder = Decoder(hparams['d_embedding'], hparams['kernel'], hparams['stride'], hparams['num_heads'], 
                            hparams['num_mha_layers'], hparams['d_ff'], hparams['length_seq'], 
                            hparams['alphabet_size'], dropout=hparams['drop'])
  
    self.decoder = PairedEncoder(hparams['d_embedding_cross'],  hparams['num_heads_cross'], hparams['d_ff_cross'],
                                      vh_encoder, vl_encoder, hparams['freeze_heavy'], hparams['freeze_light'],
                                      hparams['drop'], hparams['gate_bias'])
    
    vh_ckpt = torch.load(hparams["pre_trained_vh_ckpt"], map_location=self.device)
    self.decoder.heavy_network.load_state_dict(vh_ckpt["state_dict"]["decoder"])

    vl_ckpt = torch.load(hparams["pre_trained_vl_ckpt"], map_location=self.device)
    self.decoder.light_network.load_state_dict(vl_ckpt["state_dict"]["decoder"])


    # Codebooks
    self.vh_vqvae = VectorQuantize(
            dim=hparams['d_embedding'],
            codebook_size=hparams['num_embeddings'],
            codebook_dim=hparams['embedding_dim_code_book'],
            decay=hparams['decay'],
            kmeans_init=True,
            commitment_weight=hparams['commitment_cost']
            )
    
    self.vl_vqvae = VectorQuantize(
            dim=hparams['d_embedding'],
            codebook_size=hparams['num_embeddings'],
            codebook_dim=hparams['embedding_dim_code_book'],
            decay=hparams['decay'],
            kmeans_init=True,
            commitment_weight=hparams['commitment_cost']
            )
    
    self.vh_vqvae.load_state_dict(vh_ckpt["state_dict"]["vh_vqvae"])
    self.vl_vqvae.load_state_dict(vh_ckpt["state_dict"]["vl_vqvae"])


    # TRAINING
    self.learning_rate = hparams['learning_rate']

    # LOSS 
    if "loss" in hparams: self.loss = hparams['loss']
    else: self.loss = 'mse'
    if "gamma" in hparams: self.gamma = hparams['gamma']
    else: self.gamma = 1
    if "lambda" in hparams: self.lambda_ = hparams['lambda']
    else: self.lambda_ = 1

    # REAL-TIME ANALYSIS
    self.validation_step_outputs = []
    if 'fp_diverse_test' in hparams:
      self.fp_diverse_test = hparams['fp_diverse_test']
      self.fp_pssm = hparams['fp_pssm']
      self.fp_abnativ1_pssm = hparams['fp_abnativ1_pssm']
      self.fp_abnativ1_human = hparams['fp_abnativ1_human']
      self.fp_mouse = hparams['fp_mouse']
      self.fp_rhesus = hparams['fp_rhesus']
      self.batch_size = hparams['batch_size']

    else:
      self.fp_diverse_test = None
      self.fp_pssm = None
      self.fp_abnativ1_pssm = None
      self.fp_abnativ1_human = None
      self.fp_mouse = None
      self.fp_rhesus = None
      self.batch_size = None

    if "conservation_index" in hparams:
      self.conservation_index = hparams["conservation_index"]
    else: 
      self.conservation_index = None

    if "caa_freq" in hparams:
      self.aa_freq = hparams["aa_freq"]
    else: 
      self.aa_freq = None

    self.save_hyperparameters()

  def on_train_start(self):
    if self.conservation_index:
      with open(self.conservation_index, "rb") as f:
          conservation_indices = pickle.load(f)
          self.conservation_indices = torch.tensor(1 - np.array(conservation_indices))

    if self.aa_freq:
      with open(self.aa_freq, "rb") as f:
          aa_freq = pickle.load(f)
          logging.info(f"Working with aa_freq order: {''.join(aa_freq.keys())}. Ensure this matches the dataloader's aa order.")
          self.aa_freq = torch.tensor(list(aa_freq.values()), dtype=torch.float32).T  # (input_seq_len, alphabet_size)
    

  def forward(self, data) -> dict:
    vh_inputs = data[:][0][0][:][:]
    vh_m_inputs = data[:][1][0][:][:]

    vl_inputs = data[:][0][1][:][:]
    vl_m_inputs = data[:][1][1][:][:]

    vh_x, vl_x = self.encoder(vh_m_inputs, vl_m_inputs)
    vh_vq_outputs = self.vh_vqvae(vh_x)
    vl_vq_outputs = self.vh_vqvae(vl_x)
    vh_x_recon, vl_x_recon = self.decoder(vh_vq_outputs['quantize_projected_out'], vl_vq_outputs['quantize_projected_out'])

    # Loss computing 
    vh_recon_error_pposi = self.calculate_recon_error_pposi(vh_inputs, vh_x_recon)
    vh_recon_error_pbe = torch.mean(vh_recon_error_pposi, dim=1)
    vh_lambda_vq_output = self.lambda_ * vh_vq_outputs['loss_vq_commit_pbe']
    vh_loss_pbe = torch.add(vh_recon_error_pbe, vh_lambda_vq_output)

    vl_recon_error_pposi = self.calculate_recon_error_pposi(vl_inputs, vl_x_recon)
    vl_recon_error_pbe = torch.mean(vl_recon_error_pposi, dim=1)
    vl_lambda_vq_output = self.lambda_ * vl_vq_outputs['loss_vq_commit_pbe']
    vl_loss_pbe = torch.add(vl_recon_error_pbe, vl_lambda_vq_output)

    return {
        'vh_inputs': vh_inputs, # (batch_size, input_seq_len, alphabet_size)
        'vh_x_recon': vh_x_recon, # (batch_size, input_seq_len, alphabet_size)
        'vh_recon_error_pposi': vh_recon_error_pposi, # (batch_size, input_seq_len)
        'vh_recon_error_pbe': vh_recon_error_pbe, # (batch_size)
        'vh_loss_pbe': vh_loss_pbe, # (batch_size)
        **{f"vh_{key}": value for key, value in vh_vq_outputs.items()},

        'vl_inputs': vl_inputs, # (batch_size, input_seq_len, alphabet_size)
        'vl_x_recon': vl_x_recon, # (batch_size, input_seq_len, alphabet_size)
        'vl_recon_error_pposi': vl_recon_error_pposi, # (batch_size, input_seq_len)
        'vl_recon_error_pbe': vl_recon_error_pbe, # (batch_size)
        'vl_loss_pbe': vl_loss_pbe, # (batch_size)
        **{f"vl_{key}": value for key, value in vl_vq_outputs.items()},
    }

  def calculate_MSE_recon_error_pposi(self, inputs, x_recon, conservation_index=False, focal=False, alpha=False):
    recon_error_pres_pposi = F.mse_loss(x_recon, inputs, reduction='none')
    recon_error_pposi = torch.mean(recon_error_pres_pposi, dim=-1)
    
    if conservation_index:
        self.conservation_indices = self.conservation_indices.to(recon_error_pposi.device)
        conservation_term = self.conservation_indices ** self.gamma
        recon_error_pposi *= conservation_term
    
    if focal: 
        p_true = torch.gather(x_recon, -1, inputs.argmax(dim=-1, keepdim=True)).squeeze(-1)
        focal_term = (1 - p_true) ** self.gamma
        recon_error_pposi *= focal_term

    if alpha:
        self.aa_freq = self.aa_freq.to(recon_error_pposi.device)
        inputs = inputs.to(recon_error_pposi.device)
        index_true = inputs.argmax(dim=-1)
        true_aa_freq = self.aa_freq[torch.arange(recon_error_pposi.shape[-1]), index_true]
        alpha_term = (1 - true_aa_freq)
        recon_error_pposi *= alpha_term
    
    return recon_error_pposi

  def calculate_CE_recon_error_pposi(self, inputs, x_recon, conservation_index=False, focal=False):
    x_recon = x_recon.reshape(x_recon.shape[0], x_recon.shape[2], x_recon.shape[1])
    inputs = inputs.reshape(inputs.shape[0], inputs.shape[2], inputs.shape[1])
    recon_error_pposi = F.cross_entropy(x_recon, inputs, reduction='none')

    if conservation_index:
        self.conservation_indices = self.conservation_indices.to(recon_error_pposi.device)
        conservation_term = self.conservation_indices ** self.gamma
        recon_error_pposi *= conservation_term
    
    if focal: 
        p_true = torch.gather(x_recon, -1, inputs.argmax(dim=-1, keepdim=True)).squeeze(-1)
        focal_term = (1 - p_true) ** self.gamma
        recon_error_pposi *= focal_term

    return recon_error_pposi

  def calculate_recon_error_pposi(self, inputs, x_recon):
    # MSE
    if self.loss == 'mse':
        recon_error_pposi = self.calculate_MSE_recon_error_pposi(inputs, x_recon)
    elif self.loss == 'conservation_mse':
        recon_error_pposi = self.calculate_MSE_recon_error_pposi(inputs, x_recon, conservation_index=True)
    elif self.loss == 'focal_mse':
        recon_error_pposi = self.calculate_MSE_recon_error_pposi(inputs, x_recon, focal=True)
    elif self.loss == 'alpha_focal_mse':
        recon_error_pposi = self.calculate_MSE_recon_error_pposi(inputs, x_recon, focal=True, alpha=True)

    # CE
    elif self.loss == 'ce':
        recon_error_pposi = self.calculate_CE_recon_error_pposi(inputs, x_recon)
    elif self.loss == 'conservation_ce':
        recon_error_pposi = self.calculate_CE_recon_error_pposi(inputs, x_recon, conservation_index=True)
    elif self.loss == 'focal_ce':
        recon_error_pposi = self.calculate_CE_recon_error_pposi(inputs, x_recon, focal=True)

    else:
        raise ValueError(f"Unsupported loss type: {self.loss}")
    
    return recon_error_pposi

  def configure_optimizers(self):
    optim_groups = list(self.encoder.parameters()) + \
                    list(self.decoder.parameters()) + \
                    list(self.vqvae.parameters()) 

    return torch.optim.AdamW(optim_groups, lr=self.learning_rate)

  def training_step(self, batch, batch_idx) -> float:
    if batch_idx % 1000 == 0:
      current_time = datetime.now().strftime("%H:%M:%S %d-%m-%Y")
      logging.info(f"Training on batch {batch_idx} at {current_time}")
    
    vqvae_output = self(batch)

    loss_vqvae = torch.mean(vqvae_output['loss_pbe'])
    self.log("train_loss_vqvae", loss_vqvae, on_step=True, on_epoch=True, prog_bar=True, logger=True)

    loss_vq_commit = torch.mean(vqvae_output['loss_vq_commit_pbe'])
    self.log("train_loss_vq_commit", loss_vq_commit, on_step=True,on_epoch=True,prog_bar=True, logger=True)

    nmse_accuracy = torch.mean(vqvae_output['recon_error_pbe'])
    self.log("train_loss_nmse_recons", nmse_accuracy, on_step=True, on_epoch=True,prog_bar=True, logger=True)

    perplexity = vqvae_output['perplexity']
    self.log("train_perplexity", perplexity, on_step=True, on_epoch=True,prog_bar=True, logger=True)

    return loss_vqvae

  def on_train_epoch_start(self) -> None:
    current_time = datetime.now().strftime("%H:%M:%S %d-%m-%Y")
    logging.info(f"Training Epoch {self.current_epoch} started at {current_time}")
    return

  def on_train_epoch_end(self) -> None:
    current_time = datetime.now().strftime("%H:%M:%S %d-%m-%Y")
    logging.info(f"Training Epoch {self.current_epoch} ended at {current_time}")
    return 

  def validation_step(self, batch, batch_idx) -> None:
    """
    Perform a single validation step for a given batch during the validation epoch.

    This method evaluates a batch of sequences using the AbNatiV model, computes various nativeness scores,
    and appends the results to the validation step outputs.

    Notes
    -----
    The method performs the following steps:
    1. Initializes a dictionary to store the mean scores for the batch.
    2. Calls `get_abnativ_scores_per_batch` to evaluate the batch and compute nativeness scores.
    3. Constructs an output dictionary containing the current epoch, batch index, model mean outputs, and VHH scores.
    4. Appends the output dictionary to `self.validation_step_outputs`.
    """
    
    if batch_idx % 1000 == 0:
      current_time = datetime.now().strftime("%H:%M:%S %d-%m-%Y")
      logging.info(f"Validation on batch {batch_idx} at {current_time}")

    scored_data_dict_mean = defaultdict(list)
    # Get abnativ scores for this batch
    model_output = get_abnativ_scores_per_batch(
      model=self, 
      model_type='None', 
      batch=batch,
      scored_data_dict_mean=scored_data_dict_mean
    )

    mean_loss = torch.mean(model_output['loss_pbe'])
    mean_recon_error = torch.mean(model_output["recon_error_pbe"])

    inputs_seq = torch.argmax(model_output["inputs"], dim=-1)
    x_recon_seq = torch.argmax(model_output["x_recon"], dim=-1)
    mean_accuracy = torch.mean((inputs_seq == x_recon_seq).float()).item()

    mean_output = {
      "mean_loss": mean_loss,
      "mean_recon_error": mean_recon_error,
      "mean_accuracy": mean_accuracy,
      "perplexity": model_output["perplexity"]
    }

    score_to_keep = "AbNatiV None Score"
    scored_data_dict_mean = defaultdict(list, {score_to_keep: scored_data_dict_mean[score_to_keep]})

    output = {
      "epoch": self.current_epoch,
      "batch_num": batch_idx,
      "model_output": mean_output,
      "scores": scored_data_dict_mean,
    }
    self.validation_step_outputs.append(output)
    return 

  def log_and_save_validation_metrics(self, output_dir: str) -> None:
    # Extract outputs for the current epoch. Although validation_step_outputs should only contain scores for the current epoch, 
    # we filter them to ensure consistency and robustness.
    model_outputs = [
      out["model_output"]
      for out in self.validation_step_outputs
      if out["epoch"] == self.current_epoch
    ]

    val_losses = torch.Tensor([out["mean_loss"] for out in model_outputs])
    total_val_loss = torch.mean(val_losses)
    self.log('val_loss', total_val_loss, on_epoch=True, logger=True)

    val_accuracies = torch.Tensor([out['mean_recon_error'] for out in model_outputs])
    total_val_accuracy = torch.mean(val_accuracies)
    self.log('val_nmse_accuracy', total_val_accuracy, on_epoch=True, logger=True)

    val_perplexities = torch.Tensor([out['perplexity'] for out in model_outputs])
    total_val_perplexity = torch.mean(val_perplexities)
    self.log('val_perplexity', total_val_perplexity, on_epoch=True, logger=True)

    accuracies = torch.Tensor([out['mean_accuracy'] for out in model_outputs])
    total_val_accuracy = torch.mean(accuracies)
    self.log('val_accuracy', total_val_accuracy, on_epoch=True, logger=True)

    # Extract the specified keys from each dictionary in model_outputs
    with open(f'{output_dir}/val_model_outputs.pkl', 'wb') as f:
        pickle.dump(model_outputs, f)

  def save_scores_and_process_pssm(self, output_dir: str) -> None:
    """
    Analyze and save validation scores, score PSSM using the current model, and generate ROC and PR plots.

    This function performs the following actions:
    1. Analyzes and saves validation scores stored in self.validation_step_outputs
    2. Scores PSSM (Position-Specific Scoring Matrix) using the current model and saves the results.
    3. Runs ROC (Receiver Operating Characteristic) and PR (Precision-Recall) analyses between validation scores and PSSM scores, and saves the resulting plots.

    Parameters
    ----------
    output_dir : str
        The path to the output directory where results and plots will be saved.
    """

    # Extract scores for the current epoch. Although validation_step_outputs should only contain scores for the current epoch, 
    # we filter them to ensure consistency and robustness.
    epoch_scores = [
        out["scores"]
        for out in self.validation_step_outputs
        if out["epoch"] == self.current_epoch
    ]

    # Combine scores from all batches into a single dictionary for the current epoch.
    scored_data_dict_mean = defaultdict(list)
    for scores in epoch_scores:
        for key in scores:
            scored_data_dict_mean[key].extend(scores[key])

    # Create a pandas DataFrame for the epoch scores and save it as 'val_scores.csv' in the specified directory.
    df_mean_epoch = pd.DataFrame.from_dict(scored_data_dict_mean)
    df_mean_epoch.to_csv(f"{output_dir}/val_scores.csv")

    ### VALIDATION vs others ###
    pr_auc, roc_auc = calculate_pssm_aucs(
      model=self, 
      model_type='None', 
      df_mean_val=df_mean_epoch, 
      fp_pssm=self.fp_pssm, 
      batch_size=self.batch_size, 
      output_dir=output_dir
    )

    self.log('PR Val-PSSM', torch.tensor(pr_auc), on_epoch=True, logger=True)

    pr_auc, roc_auc = calculate_pssm_aucs(
      model=self, 
      model_type='None', 
      df_mean_val=df_mean_epoch, 
      fp_pssm=self.fp_abnativ1_pssm, 
      batch_size=self.batch_size, 
      output_dir=output_dir
    )

    self.log('PR Val-AbNatiV1-PSSM', torch.tensor(pr_auc), on_epoch=True, logger=True)

    pr_auc, roc_auc = calculate_pssm_aucs(
      model=self, 
      model_type='None', 
      df_mean_val=df_mean_epoch, 
      fp_pssm=self.fp_abnativ1_human, 
      batch_size=self.batch_size, 
      output_dir=output_dir
    )

    self.log('PR Val-AbNatiV1-Human', torch.tensor(pr_auc), on_epoch=True, logger=True)

    pr_auc, roc_auc = calculate_pssm_aucs(
      model=self, 
      model_type='None', 
      df_mean_val=df_mean_epoch, 
      fp_pssm=self.fp_mouse, 
      batch_size=self.batch_size, 
      output_dir=output_dir
    )

    self.log('PR Val-Mouse', torch.tensor(pr_auc), on_epoch=True, logger=True)

    pr_auc, roc_auc = calculate_pssm_aucs(
      model=self, 
      model_type='None', 
      df_mean_val=df_mean_epoch, 
      fp_pssm=self.fp_rhesus, 
      batch_size=self.batch_size, 
      output_dir=output_dir
    )

    self.log('PR Val-Rhesus', torch.tensor(pr_auc), on_epoch=True, logger=True)

    pr_auc, roc_auc = calculate_pssm_aucs(
      model=self, 
      model_type='None', 
      df_mean_val=df_mean_epoch, 
      fp_pssm=self.fp_diverse_test, 
      batch_size=self.batch_size, 
      output_dir=output_dir
    )

    self.log('PR Val-Diverse_Test', torch.tensor(pr_auc), on_epoch=True, logger=True)

    ### ABNATIV1 TEST vs others ###
    df_mean_diverse_test = evaluate_pssm(self, 'None', self.fp_diverse_test, self.batch_size)

    pr_auc, roc_auc = calculate_pssm_aucs(
      model=self, 
      model_type='None', 
      df_mean_val=df_mean_diverse_test, 
      fp_pssm=self.fp_pssm, 
      batch_size=self.batch_size, 
      output_dir=output_dir
    )

    self.log('PR Diverse_Test-PSSM', torch.tensor(pr_auc), on_epoch=True, logger=True)

    pr_auc, roc_auc = calculate_pssm_aucs(
      model=self, 
      model_type='None', 
      df_mean_val=df_mean_diverse_test, 
      fp_pssm=self.fp_abnativ1_pssm, 
      batch_size=self.batch_size, 
      output_dir=output_dir
    )

    self.log('PR Diverse_Test-AbNatiV1-PSSM', torch.tensor(pr_auc), on_epoch=True, logger=True)

    pr_auc, roc_auc = calculate_pssm_aucs(
      model=self, 
      model_type='None', 
      df_mean_val=df_mean_diverse_test, 
      fp_pssm=self.fp_abnativ1_human, 
      batch_size=self.batch_size, 
      output_dir=output_dir
    )

    self.log('PR Diverse_Test-AbNatiV1-Human', torch.tensor(pr_auc), on_epoch=True, logger=True)

    pr_auc, roc_auc = calculate_pssm_aucs(
      model=self, 
      model_type='None', 
      df_mean_val=df_mean_diverse_test, 
      fp_pssm=self.fp_mouse, 
      batch_size=self.batch_size, 
      output_dir=output_dir
    )

    self.log('PR Diverse_Test-Mouse', torch.tensor(pr_auc), on_epoch=True, logger=True)
  
    pr_auc, roc_auc = calculate_pssm_aucs(
      model=self, 
      model_type='None', 
      df_mean_val=df_mean_diverse_test, 
      fp_pssm=self.fp_rhesus, 
      batch_size=self.batch_size, 
      output_dir=output_dir
    )

    self.log('PR Diverse_Test-Rhesus', torch.tensor(pr_auc), on_epoch=True, logger=True)



  def run_uf_grafting(self, output_dir: str) -> None:
    """
    Run the UF grafting discrimination test
    Parameters
    ----------
    output_dir : str
        The path to the output directory where results and plots will be saved.
    """

    aho_selected_portion = list(cdr1_aho_indices) + list(cdr2_aho_indices) + list(cdr3_aho_indices)
    df_score = evaluate_portion_score(self, 'None', self.fp_al_uf, self.batch_size, aho_selected_portion)

    df_raw = pd.read_csv(self.fp_uf_raw)

    count_right_move = 0
    for k in range (0,len(df_score)-1,2):
        x1 = df_score['AbNatiV selected portion score'][k] # Native
        x2 = df_score['AbNatiV selected portion score'][k+1] # Grafted
        dx = x2 - x1
        
   
        y1 = df_raw['Kd (nM)'][k]
        y2 = df_raw['Kd (nM)'][k+1]
        dy=  y2 - y1
        
        if dx < 0:
            count_right_move += 1

    self.log('Correctly predicted UF-grafting', torch.tensor(count_right_move), on_epoch=True, logger=True)


  def on_validation_epoch_end(self) -> None:
    """
    Handles the end of a validation epoch.

    This method performs the following actions at the end of each validation epoch:
    1. Logs the current time and epoch number.
    2. Creates an output directory for the current epoch if it doesn't already exist.
    3. Logs and saves validation metrics to the output directory.
    4. Analyzes and saves validation scores stored in self.validation_step_outputs in a .pkl file.
       The saved data includes:
       {
           "accuracy": <accuracy_value>,
           "filtered_model_outputs": [
               {'loss_pbe': <value>, 'recon_error_pbe': <value>, 'perplexity': <value>},
               ...
           ]
       }
    5. Scores PSSM (Position-Specific Scoring Matrix) using the current model and saves the results.
    6. Runs ROC (Receiver Operating Characteristic) and PR (Precision-Recall) analyses between validation scores and PSSM scores, and saves the resulting plots.
    7. Clears the validation step outputs to prepare for the next epoch.
    """
    current_time = datetime.now().strftime("%H:%M:%S %d-%m-%Y")
    logging.info(f"Validation Epoch {self.current_epoch} finished at {current_time}")

    output_dir = f"analysis/{self.run_name}/{self.current_epoch}"
    if not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
  
    self.log_and_save_validation_metrics(output_dir)
    self.save_scores_and_process_pssm(output_dir)

    if self.fp_al_uf:
      self.run_uf_grafting(output_dir)

    self.validation_step_outputs = []

    return

