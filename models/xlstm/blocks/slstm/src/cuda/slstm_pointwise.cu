// Copyright (c) NXAI GmbH and its affiliates 2023
// Korbinian Poeppel
//
// Modified 2026 by Aathira for MG-sLSTM (forward and backward kernels).
//
// sLSTM pointwise variant: CIFG (coupled input-forget gate) + tanh output gate
//   - forget gate is coupled:  f = 1 - i  (the f slot has no parameters and is ignored)
//   - stabiliser: running max  m_t = max(i_raw_t, m_{t-1})
//   - output gate activation:  o = tanh(o_raw)   (instead of sigmoid)
//   - no peephole connections

#include "../util/cuda_error.h"
#include "../util/inline_ops.cuh"
#include <cublas_v2.h>

#include "slstm.h"
#include "slstm_pointwise.cuh"

#include <cuda_device_runtime_api.h>
#include <cuda_runtime_api.h>

#ifndef SLSTM_NUM_GATES
#define SLSTM_NUM_GATES 4
#define SLSTM_GRADIENT_RECURRENT_CLIPVAL 0.
#define SLSTM_GRADIENT_RECURRENT_CLIPVAL_VALID false
#endif

static_assert(SLSTM_NUM_GATES == 4, "Gates must be 4");

namespace slstm {

template <bool Training>
__global__ void SLSTMPointwiseForward(
    const int batch_dim, const int hidden_dim, const int num_heads,
    const SLSTM_DTYPE_G *Wx,
    const SLSTM_DTYPE_G *Ry,
    const SLSTM_DTYPE_B *b,
    const SLSTM_DTYPE_S *s,
    const uint s_stride,
    SLSTM_DTYPE_S *s_out,
    const uint s_out_stride,
    SLSTM_DTYPE_G *g_r_out,
    SLSTM_DTYPE_G *g_i_out) {

  const int row = blockDim.x * blockIdx.x + threadIdx.x;
  const int col = blockDim.y * blockIdx.y + threadIdx.y;
  const int head_dim = hidden_dim / num_heads;
  const int head_idx = (blockDim.z * blockIdx.z + threadIdx.z) * head_dim;
  if (row >= head_dim || col >= batch_dim) return;

  const int widx = col * (hidden_dim * 4) + row + 4 * head_idx;
  const int oidx = col * hidden_dim + row + head_idx;

  const float c_cur = type2float(s[oidx + 1 * s_stride]);
  const float n_cur = type2float(s[oidx + 2 * s_stride]);
  const float m_cur = type2float(s[oidx + 3 * s_stride]);

  const float iraw =
      type2float(Wx[widx + 0 * head_dim]) +
      type2float(Ry[widx + 0 * head_dim]) +
      type2float(b[row + 0 * head_dim + 4 * head_idx]);

  const float zraw =
      type2float(Wx[widx + 2 * head_dim]) +
      type2float(Ry[widx + 2 * head_dim]) +
      type2float(b[row + 2 * head_dim + 4 * head_idx]);

  const float oraw =
      type2float(Wx[widx + 3 * head_dim]) +
      type2float(Ry[widx + 3 * head_dim]) +
      type2float(b[row + 3 * head_dim + 4 * head_idx]);

  // Running-max stabiliser (no forget gate involved). Since m_new >= iraw,
  // igate is in (0, 1], which keeps fgate = 1 - igate in [0, 1).
  const float m_new = (eq_zero_g(n_cur)) ? iraw : max_g(iraw, m_cur);

  const float igate = exp_g(iraw - m_new);   // exponential input gate (stabilized)
  const float fgate = 1.f - igate;           // CIFG: coupled forget gate
  const float zval  = tanh_g(zraw);          // cell input
  const float ogate = tanh_g(oraw);          // tanh output gate

  const float c_new = fgate * c_cur + igate * zval;
  const float n_new = fgate * n_cur + igate;
  float y_new = ogate * (c_new / n_new);

#if SLSTM_FORWARD_CLIPVAL_VALID
  y_new = clip_val_g(y_new, -(float)SLSTM_FORWARD_CLIPVAL,
                     (float)SLSTM_FORWARD_CLIPVAL);
#endif

  s_out[oidx + 0 * s_out_stride] = float2type<SLSTM_DTYPE_S>(y_new);
  s_out[oidx + 1 * s_out_stride] = float2type<SLSTM_DTYPE_S>(c_new);
  s_out[oidx + 2 * s_out_stride] = float2type<SLSTM_DTYPE_S>(n_new);
  s_out[oidx + 3 * s_out_stride] = float2type<SLSTM_DTYPE_S>(m_new);

  if (Training) {
    g_r_out[widx + 0 * head_dim] = float2type<SLSTM_DTYPE_G>(igate);
    g_r_out[widx + 1 * head_dim] = float2type<SLSTM_DTYPE_G>(fgate);
    g_r_out[widx + 2 * head_dim] = float2type<SLSTM_DTYPE_G>(zval);
    g_r_out[widx + 3 * head_dim] = float2type<SLSTM_DTYPE_G>(ogate);
  }
}

__global__ void SLSTMPointwiseBackward(
    const int batch_dim, const int hidden_dim, const int num_heads,
    const SLSTM_DTYPE_S *s, const uint s_stride, const SLSTM_DTYPE_G *g_r,
    const SLSTM_DTYPE_G *g_i, const SLSTM_DTYPE_B *b,
    const SLSTM_DTYPE_S *s_new, const uint s_new_stride,
    const SLSTM_DTYPE_S *ds_new, const uint ds_new_stride,
    SLSTM_DTYPE_S *ds_inout, const uint ds_inout_stride,
    SLSTM_DTYPE_G *dg_r_out, SLSTM_DTYPE_G *dg_i_out, SLSTM_DTYPE_G *dg_b_out) {

  const int row = blockDim.x * blockIdx.x + threadIdx.x;
  const int col = blockDim.y * blockIdx.y + threadIdx.y;
  const int head_dim = hidden_dim / num_heads;
  const int head_idx = (blockDim.z * blockIdx.z + threadIdx.z) * head_dim;
  if (row >= head_dim || col >= batch_dim) return;

  const int bidx = col * hidden_dim + row + head_idx;
  const int widx = col * (hidden_dim * 4) + row + 4 * head_idx;

  const float dy = type2float(ds_new[bidx + 0 * ds_new_stride]) +
                   type2float(ds_inout[bidx + 0 * ds_inout_stride]);
  float dc = type2float(ds_new[bidx + 1 * ds_new_stride]) +
             type2float(ds_inout[bidx + 1 * ds_inout_stride]);
  float dn = type2float(ds_new[bidx + 2 * ds_new_stride]) +
             type2float(ds_inout[bidx + 2 * ds_inout_stride]);

  const float igate = type2float(g_r[widx + 0 * head_dim]);
  const float zval  = type2float(g_r[widx + 2 * head_dim]);
  const float ogate = type2float(g_r[widx + 3 * head_dim]);
  const float fgate = 1.f - igate;

  const float c_prev = type2float(s[bidx + 1 * s_stride]);
  const float n_prev = type2float(s[bidx + 2 * s_stride]);
  const float y_new  = type2float(s_new[bidx + 0 * s_new_stride]);
  const float c_new  = type2float(s_new[bidx + 1 * s_new_stride]);
  const float n_new  = type2float(s_new[bidx + 2 * s_new_stride]);

  // y = o * c_new / n_new
  const float dy_inter = dy / n_new;
  dc += dy_inter * ogate;          // dy/dc_new =  o / n_new
  dn -= dy_inter * y_new;          // dy/dn_new = -y / n_new

  // c_new = (1-i) c_prev + i z ;  n_new = (1-i) n_prev + i ;  i = exp(iraw - m)
  const float di     = igate * (dc * (zval - c_prev) + dn * (1.f - n_prev));
  const float dz     = dc * igate * d_tanh_g(zval);
  const float do_raw = dy * (c_new / n_new) * (1.f - ogate * ogate);  // tanh'

  const float dc_prev = fgate * dc;
  const float dn_prev = fgate * dn;

  ds_inout[bidx + 0 * ds_inout_stride] = float2type<SLSTM_DTYPE_S>(0.f);
  ds_inout[bidx + 1 * ds_inout_stride] = float2type<SLSTM_DTYPE_S>(dc_prev);
  ds_inout[bidx + 2 * ds_inout_stride] = float2type<SLSTM_DTYPE_S>(dn_prev);
  ds_inout[bidx + 3 * ds_inout_stride] = float2type<SLSTM_DTYPE_S>(0.f);

  dg_r_out[widx + 0 * head_dim] = float2type<SLSTM_DTYPE_G>(di);
  dg_r_out[widx + 1 * head_dim] = float2type<SLSTM_DTYPE_G>(0.f);  // CIFG: no separate forget grad
  dg_r_out[widx + 2 * head_dim] = float2type<SLSTM_DTYPE_G>(dz);
  dg_r_out[widx + 3 * head_dim] = float2type<SLSTM_DTYPE_G>(do_raw);
}

SLSTM_POST_DEFINITIONS
} // namespace slstm
