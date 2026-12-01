"""PatchTST with a temporal (timestamp-based) positional encoding.

Instead of the learned per-position vector W_pos, each patch gets an encoding
computed from its calendar time:

    1. Take the time features of every step in the input window (for hourly data:
       hour of day, day of week, day of month, day of year, each scaled to [-0.5, 0.5]).
    2. Cut them into patches exactly like the series, and average within each patch.
    3. Project the averaged features to d_model with a learned linear layer.
    4. Add the result to the patch embeddings, in place of W_pos.

The original PatchTST code is reused unchanged; this file only subclasses it.

The model is registered as "PatchTemporal". The name deliberately does not
contain "TST" or "Linear", so the original exp_main.py training loop calls it
with the timestamps: model(batch_x, batch_x_mark, dec_inp, batch_y_mark).
"""
import torch
from torch import nn, Tensor

from layers.PatchTST_backbone import PatchTST_backbone, TSTiEncoder
from utils.timefeatures import time_features_from_frequency_str


class TemporalTSTiEncoder(TSTiEncoder):
    """TSTiEncoder whose positional encoding is a projection of patch timestamps."""

    def __init__(self, n_time_feats, d_model, **kwargs):
        kwargs.pop('pe', None)
        kwargs.pop('learn_pe', None)
        super().__init__(d_model=d_model, pe='zeros', learn_pe=False, **kwargs)
        del self.W_pos                                   # replaced by W_time
        self.W_time = nn.Linear(n_time_feats, d_model)

    def forward(self, x, x_mark) -> Tensor:          # x: [bs x nvars x patch_len x patch_num]; x_mark: [bs x patch_num x n_time_feats]
        n_vars = x.shape[1]
        x = x.permute(0, 1, 3, 2)                        # x: [bs x nvars x patch_num x patch_len]
        x = self.W_P(x)                                  # x: [bs x nvars x patch_num x d_model]
        u = torch.reshape(x, (x.shape[0] * x.shape[1], x.shape[2], x.shape[3]))  # u: [bs * nvars x patch_num x d_model]

        # Temporal positional encoding: same timestamps for every variable of a sample.
        # u is ordered sample-major (sample 0's variables, then sample 1's, ...),
        # so repeat_interleave lines each sample's encoding up with its variables.
        t = self.W_time(x_mark).repeat_interleave(n_vars, dim=0)  # t: [bs * nvars x patch_num x d_model]
        u = self.dropout(u + t)

        z = self.encoder(u)                              # z: [bs * nvars x patch_num x d_model]
        z = torch.reshape(z, (-1, n_vars, z.shape[-2], z.shape[-1]))  # z: [bs x nvars x patch_num x d_model]
        z = z.permute(0, 1, 3, 2)                        # z: [bs x nvars x d_model x patch_num]
        return z


class TemporalBackbone(PatchTST_backbone):
    """PatchTST_backbone that also patches the time features and feeds them to the encoder."""

    def __init__(self, n_time_feats, **kw):
        super().__init__(**kw)
        patch_num = self.head_nf // kw['d_model']
        # Swap the original encoder for the temporal one, with identical settings.
        self.backbone = TemporalTSTiEncoder(n_time_feats=n_time_feats, patch_num=patch_num, **kw)

    def forward(self, z, x_mark):                        # z: [bs x nvars x seq_len]; x_mark: [bs x seq_len x n_time_feats]
        if self.revin:
            z = z.permute(0, 2, 1)
            z = self.revin_layer(z, 'norm')
            z = z.permute(0, 2, 1)

        # Patch the series (as in the original)
        if self.padding_patch == 'end':
            z = self.padding_patch_layer(z)
        z = z.unfold(dimension=-1, size=self.patch_len, step=self.stride)  # z: [bs x nvars x patch_num x patch_len]
        z = z.permute(0, 1, 3, 2)                        # z: [bs x nvars x patch_len x patch_num]

        # Patch the time features the same way, then average within each patch
        m = x_mark.permute(0, 2, 1)                      # m: [bs x n_time_feats x seq_len]
        if self.padding_patch == 'end':
            m = self.padding_patch_layer(m)
        m = m.unfold(dimension=-1, size=self.patch_len, step=self.stride).mean(-1)  # m: [bs x n_time_feats x patch_num]
        m = m.permute(0, 2, 1)                           # m: [bs x patch_num x n_time_feats]

        z = self.backbone(z, m)                          # z: [bs x nvars x d_model x patch_num]
        z = self.head(z)                                 # z: [bs x nvars x target_window]

        if self.revin:
            z = z.permute(0, 2, 1)
            z = self.revin_layer(z, 'denorm')
            z = z.permute(0, 2, 1)
        return z


class Model(nn.Module):
    def __init__(self, configs):
        super().__init__()
        if configs.embed != 'timeF':
            raise ValueError("PatchTemporal needs --embed timeF (scaled time features).")
        if configs.decomposition:
            raise ValueError("PatchTemporal does not support --decomposition 1.")

        # Number of time features depends on --freq (h: 4, t: 5, d: 3, ...)
        n_time_feats = len(time_features_from_frequency_str(configs.freq))

        # Same defaults as models/PatchTST.py
        self.model = TemporalBackbone(
            n_time_feats=n_time_feats,
            c_in=configs.enc_in, context_window=configs.seq_len, target_window=configs.pred_len,
            patch_len=configs.patch_len, stride=configs.stride, max_seq_len=1024,
            n_layers=configs.e_layers, d_model=configs.d_model, n_heads=configs.n_heads,
            d_k=None, d_v=None, d_ff=configs.d_ff, norm='BatchNorm', attn_dropout=0.,
            dropout=configs.dropout, act='gelu', key_padding_mask='auto', padding_var=None,
            attn_mask=None, res_attention=True, pre_norm=False, store_attn=False,
            fc_dropout=configs.fc_dropout, head_dropout=configs.head_dropout,
            padding_patch=configs.padding_patch, pretrain_head=False, head_type='flatten',
            individual=configs.individual, revin=configs.revin, affine=configs.affine,
            subtract_last=configs.subtract_last, verbose=False,
        )

    def forward(self, x, x_mark, *unused):              # x: [bs x seq_len x nvars]; x_mark: [bs x seq_len x n_time_feats]
        x = x.permute(0, 2, 1)                           # x: [bs x nvars x seq_len]
        x = self.model(x, x_mark)
        return x.permute(0, 2, 1)                        # x: [bs x pred_len x nvars]
