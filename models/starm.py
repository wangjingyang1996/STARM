"""STARM model entrypoint.

This module provides the STARM architecture plus a `build_model_config` helper.

"""

from __future__ import annotations

import math
from typing import Any, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# 1. Basic Components
# ==============================================================================

class GLU(nn.Module):
    """Gated Linear Unit (GLU).
    
    Applies a gating mechanism over the last dimension, splitting the input 
    features into value and gate, and controls information flow via Sigmoid.
    """

    def __init__(self, input_size, output_size=None):
        super().__init__()
        if output_size is None:
            output_size = input_size
        self.layer = nn.Linear(input_size, output_size * 2)

    def forward(self, x):
        val, gate = self.layer(x).chunk(2, dim=-1)
        return val * torch.sigmoid(gate)


class AddAndNorm(nn.Module):
    """Residual Connection followed by Layer Normalization."""

    def __init__(self, hidden_size):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size, eps=1e-3)

    @staticmethod
    def _adjust_for_shape_mismatch(
        x: torch.Tensor, skip: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Defensive shape adjustment for misaligned input dimensions."""
        if (
            x.dim() == 2
            and skip.dim() == 3
            and skip.shape[1] == 1
            and x.shape == (skip.shape[0], skip.shape[2])
        ):
            return x, skip.squeeze(1)

        if (
            x.dim() == 3
            and skip.dim() == 2
            and x.shape[1] == 1
            and x.shape == (x.shape[0], x.shape[2])
        ):
            return x.squeeze(1), skip

        return x, skip

    def forward(self, x, skip):
        x, skip = self._adjust_for_shape_mismatch(x, skip)

        if x.shape != skip.shape:
            if x.dim() != skip.dim():
                raise RuntimeError(
                    f"AddAndNorm shape mismatch: x.dim={x.dim()} skip.dim={skip.dim()}"
                )
            if x.shape[:-1] != skip.shape[:-1]:
                raise RuntimeError(
                    f"AddAndNorm shape mismatch (non-last dims): x={x.shape} skip={skip.shape}"
                )
            d_x = x.shape[-1]
            d_s = skip.shape[-1]
            if d_s > d_x:
                skip = skip[..., :d_x]
            elif d_s < d_x:
                pad = (0, d_x - d_s)
                skip = torch.nn.functional.pad(skip, pad)
        return self.norm(x + skip)


class GatedResidualNetwork(nn.Module):
    """Gated Residual Network (GRN).
    
    Supports adaptive information extraction and modulation for both 
    global contexts and local spatial features.
    """

    def __init__(
        self, input_size, hidden_size, output_size, dropout=0.1, context_size=None
    ):
        super().__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.elu = nn.ELU()
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        
        # Explicitly pass hidden_size to GLU to ensure channel dimension alignment
        self.glu = GLU(hidden_size, output_size)
        self.add_norm = AddAndNorm(output_size)

        if context_size is not None:
            self.context_proj = nn.Linear(context_size, hidden_size, bias=False)
        else:
            self.context_proj = None

        if input_size != output_size:
            self.skip_proj = nn.Linear(input_size, output_size)
        else:
            self.skip_proj = None

    def forward(self, x, context=None):
        is_spatial_x = x.dim() == 4
        if is_spatial_x:
            # Transform to (B, H, W, C) so Linear processes the channel dimension
            x = x.permute(0, 2, 3, 1).contiguous()

        skip = self.skip_proj(x) if self.skip_proj is not None else x
        x_enc = self.fc1(x)

        if context is not None and self.context_proj is not None:
            is_spatial_c = context.dim() == 4
            if is_spatial_c:
                context = context.permute(0, 2, 3, 1).contiguous()

            c_enc = self.context_proj(context)

            # Context broadcasting logic
            if is_spatial_x and not is_spatial_c:
                c_enc = c_enc.view(c_enc.size(0), 1, 1, c_enc.size(1))
            elif x_enc.dim() == 3 and c_enc.dim() == 2:
                c_enc = c_enc.unsqueeze(1)

            x_enc = x_enc + c_enc

        x_enc = self.elu(x_enc)
        x_enc = self.fc2(x_enc)
        x_enc = self.dropout(x_enc)

        gating_layer = self.glu(x_enc)
        out = self.add_norm(gating_layer, skip)

        if is_spatial_x:
            # Restore standard spatial feature map shape (B, C, H, W)
            out = out.permute(0, 3, 1, 2).contiguous()

        return out


# ==============================================================================
# 2. Variable Selection Network (VSN)
# ==============================================================================

class VariableSelectionNetwork(nn.Module):
    """Variable Selection Network (VSN).
    
    Adaptively filters and weights various input physical/environmental 
    features at each time step.
    """

    def __init__(self, num_inputs, hidden_size, dropout=0.1, context_size=None):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_inputs = num_inputs

        self.weight_grn = GatedResidualNetwork(
            num_inputs * hidden_size, hidden_size, num_inputs, dropout, context_size
        )
        self.var_grns = nn.ModuleList(
            [
                GatedResidualNetwork(hidden_size, hidden_size, hidden_size, dropout)
                for _ in range(num_inputs)
            ]
        )

    def forward(self, x, context=None):
        weights = F.softmax(self.weight_grn(x, context=context), dim=-1)
        x_split = torch.split(x, self.hidden_size, dim=-1)
        processed_vars = [grn(feat) for grn, feat in zip(self.var_grns, x_split)]
        
        x_transformed = torch.stack(processed_vars, dim=-2)
        weights_expanded = weights.unsqueeze(-1)
        combined = torch.sum(weights_expanded * x_transformed, dim=-2)
        
        return combined, weights


# ==============================================================================
# 3. Physics-Informed Feature Encoder Components
# ==============================================================================

class HydrologicalVariableAdjustment(nn.Module):
    """Hydrological Variable Adjustment Network (REC Mechanism)."""

    def __init__(
        self,
        n_main_vars,
        n_aux_vars,
        hidden_size,
        img_size,
        stride,
        dropout=0.1,
    ):
        super().__init__()
        self.has_aux = n_aux_vars > 0

        # Main variable feature extraction
        self.grn_main = GatedResidualNetwork(
            n_main_vars * hidden_size, hidden_size, hidden_size, dropout
        )

        if self.has_aux:
            # Auxiliary variable feature refinement
            self.grn_aux = GatedResidualNetwork(
                n_aux_vars * hidden_size, hidden_size, hidden_size, dropout
            )
            # Modulation parameter generator (Conv2d 1x1 mapping)
            self.param_generator = nn.Conv2d(hidden_size, hidden_size, kernel_size=1)

    def forward(self, x_main, x_aux=None):
        main_feat = self.grn_main(x_main)

        if self.has_aux and x_aux is not None:
            aux_feat = self.grn_aux(x_aux)

            # Defensive Check: Prevent dimension loss leading to invalid memory access
            if aux_feat.dim() != 4:
                raise ValueError(f"aux_feat must be 4D, currently {aux_feat.dim()}D. shape={aux_feat.shape}")

            # Generate 1 + tanh physical modulation factor
            modulation = self.param_generator(aux_feat)
            modulator = 1.0 + torch.tanh(modulation)

            if main_feat.shape != modulator.shape:
                 raise ValueError(f"Shape mismatch: main_feat={main_feat.shape}, modulator={modulator.shape}")

            feat = main_feat * modulator
        else:
            feat = main_feat

        return feat


class SpatialVariableEncoder(nn.Module):
    """Spatial Feature Maps Encoder using 2D CNNs and Global Residual Connection."""

    def __init__(self, in_channels, hidden_size, img_size, stride):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(in_channels, hidden_size, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(hidden_size),
            nn.ReLU(),
            nn.Conv2d(
                hidden_size,
                hidden_size * 2,
                kernel_size=3,
                stride=stride,
                padding=1,
            ),
            nn.ReLU(),
        )
        self.flat_dim = self._get_flat_dim((in_channels, *img_size))
        self.proj = nn.Linear(self.flat_dim, hidden_size)
        self.glu = GLU(hidden_size)
        self.add_norm = AddAndNorm(hidden_size)

    def _get_flat_dim(self, shape):
        with torch.no_grad():
            dummy = torch.zeros(1, *shape)
            out = self.cnn(dummy)
            return int(torch.prod(torch.tensor(out.shape[1:])))

    def forward(self, x):
        feat = self.cnn(x)
        feat = feat.flatten(1)
        feat = self.proj(feat)
        skip = x.mean(dim=[-1, -2])
        output = self.add_norm(self.glu(feat), skip)
        return output


class PhysicsInformedFeatureEncoder(nn.Module):
    """Physics-Informed Spatial and Multivariable Compound Encoder.
    
    Includes memory optimization implementations and robust structural separations.
    """

    def __init__(self, hidden_size, config):
        super().__init__()
        self.hidden_size = hidden_size
        img_size = config["img_size"]
        stride = config["patch_stride"]
        dropout = config.get("dropout", 0.1)

        self.static_cat_indices = config.get("static_cat_indices", [])
        self.static_cat_counts = config.get("static_cat_counts", [])
        self.static_channels = config["static_channels"]
        self.dyn_channels = config["dyn_channels"]

        self.static_cont_indices = [
            i for i in range(self.static_channels) if i not in self.static_cat_indices
        ]

        self.static_cat_transformers = nn.ModuleDict(
            {
                str(idx): nn.Embedding(count, hidden_size)
                for idx, count in zip(self.static_cat_indices, self.static_cat_counts)
            }
        )

        self.static_cont_transformers = nn.ModuleDict(
            {
                str(idx): nn.Conv2d(1, hidden_size, kernel_size=1)
                for idx in self.static_cont_indices
            }
        )

        self.dyn_cont_transformers = nn.ModuleList(
            [nn.Conv2d(1, hidden_size, kernel_size=1) for _ in range(self.dyn_channels)]
        )

        self.static_groups = config.get("static_groups", {})
        self.static_group_names = list(self.static_groups.keys())

        self.static_group_fusion_grns = nn.ModuleDict()
        self.static_group_spatial_encoders = nn.ModuleDict()

        for grp_name, indices in self.static_groups.items():
            self.static_group_fusion_grns[grp_name] = GatedResidualNetwork(
                len(indices) * hidden_size,
                hidden_size,
                hidden_size,
                dropout,
            )
            self.static_group_spatial_encoders[grp_name] = SpatialVariableEncoder(
                hidden_size,
                hidden_size,
                img_size,
                stride,
            )

        self.num_static_features = len(self.static_groups)

        self.physical_groups = config.get("physical_groups", {})
        self.group_names = list(self.physical_groups.keys())
        
        self.group_adjusters = nn.ModuleDict()
        self.group_spatial_encoders = nn.ModuleDict()

        for name, group in self.physical_groups.items():
            n_main = len(group["main"])
            n_aux = len(group["aux"])

            if n_aux > 0:
                self.group_adjusters[name] = HydrologicalVariableAdjustment(
                    n_main,
                    n_aux,
                    hidden_size,
                    img_size,
                    stride,
                    dropout,
                )
            else:
                self.group_adjusters[name] = GatedResidualNetwork(
                    n_main * hidden_size,
                    hidden_size,
                    hidden_size,
                    dropout,
                )

            self.group_spatial_encoders[name] = SpatialVariableEncoder(
                hidden_size,
                hidden_size,
                img_size,
                stride,
            )

        self.num_dynamic_features = len(self.physical_groups)

    def forward(self, x_d, x_s):
        B, T, C_dyn, H, W = x_d.shape
        s_indiv_feats = {}

        for idx in self.static_cat_indices:
            cat_map = x_s[:, idx, :, :].long()
            emb = self.static_cat_transformers[str(idx)](cat_map)
            emb = emb.permute(0, 3, 1, 2).contiguous()
            s_indiv_feats[idx] = emb

        for idx in self.static_cont_indices:
            cont_map = x_s[:, idx : idx + 1, :, :]
            s_indiv_feats[idx] = self.static_cont_transformers[str(idx)](cont_map)

        x_d_flat = x_d.view(B * T, C_dyn, H, W)
        d_indiv_feats = []
        for i in range(C_dyn):
            dyn_map = x_d_flat[:, i : i + 1, :, :]
            d_indiv_feats.append(self.dyn_cont_transformers[i](dyn_map))

        # Core memory mechanism: Aggregate into a single large tensor and destroy the list
        d_indiv_tensor = torch.cat(d_indiv_feats, dim=1)
        del d_indiv_feats

        stat_vecs = []
        for grp_name in self.static_group_names:
            indices = self.static_groups[grp_name]
            grp_concat = torch.cat([s_indiv_feats[idx] for idx in indices], dim=1)
            grp_fused = self.static_group_fusion_grns[grp_name](grp_concat)
            grp_vec = self.static_group_spatial_encoders[grp_name](grp_fused)
            stat_vecs.append(grp_vec)

        static_out = torch.cat(stat_vecs, dim=-1)

        dyn_vecs = []
        for name in self.group_names:
            group = self.physical_groups[name]
            main_idx = group["main"]
            aux_idx = group["aux"]

            # Accurately slice directly from the continuous large tensor
            main_slices = []
            for i in main_idx:
                main_slices.append(d_indiv_tensor[:, i*self.hidden_size : (i+1)*self.hidden_size, :, :])
            x_main = torch.cat(main_slices, dim=1)
            
            adjuster = self.group_adjusters[name]
            spatial_encoder = self.group_spatial_encoders[name]

            if aux_idx:
                aux_slices = []
                for i in aux_idx:
                    aux_slices.append(d_indiv_tensor[:, i*self.hidden_size : (i+1)*self.hidden_size, :, :])
                x_aux = torch.cat(aux_slices, dim=1)
                
                fused_feat = adjuster(x_main.contiguous(), x_aux.contiguous())
                # Memory cleanup
                del x_aux, aux_slices
            else:
                fused_feat = adjuster(x_main.contiguous())

            # Defensive block: Ensure 4D tensors before entering CNN phases
            if fused_feat.dim() != 4:
                raise ValueError(f"Features fed to CNN must be 4D. Current={fused_feat.dim()}D")

            out = spatial_encoder(fused_feat)
            dyn = out.view(B, T, self.hidden_size)
            dyn_vecs.append(dyn)
            
            # Memory cleanup: Release temporary tensor maps to prevent OOM
            del x_main, main_slices, fused_feat

        dynamic_out = torch.cat(dyn_vecs, dim=-1)
        return dynamic_out, static_out


# ==============================================================================
# 4. Static Covariate Encoder (SCE)
# ==============================================================================

class StaticCovariateEncoder(nn.Module):
    """Static Covariate Encoder (SCE)."""

    def __init__(self, num_static_vars, hidden_size, dropout=0.1):
        super().__init__()
        self.vsn = VariableSelectionNetwork(num_static_vars, hidden_size, dropout)
        self.c_s = GatedResidualNetwork(hidden_size, hidden_size, hidden_size, dropout)
        self.c_e = GatedResidualNetwork(hidden_size, hidden_size, hidden_size, dropout)
        self.c_h = GatedResidualNetwork(hidden_size, hidden_size, hidden_size, dropout)
        self.c_c = GatedResidualNetwork(hidden_size, hidden_size, hidden_size, dropout)

    def forward(self, x_static):
        x_static_unsqueezed = x_static.unsqueeze(1)
        xi, weights = self.vsn(x_static_unsqueezed)
        xi = xi.squeeze(1)
        return self.c_s(xi), self.c_e(xi), self.c_h(xi), self.c_c(xi), weights


# ==============================================================================
# 5. Sequence Encoder
# ==============================================================================

class SequenceEncoder(nn.Module):
    """Historical Sequence Encoder (LSTM-based)."""

    def __init__(self, in_channels, hidden_size, dropout=0.1):
        super().__init__()
        self.lstm = nn.LSTM(in_channels, hidden_size, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.glu = GLU(hidden_size)
        self.add_norm = AddAndNorm(hidden_size)

    def forward(self, d_selected, ch, cc):
        h0, c0 = ch.unsqueeze(0), cc.unsqueeze(0)
        lstm_out_full, _ = self.lstm(d_selected, (h0, c0))
        x_dropped = self.dropout(lstm_out_full)
        lstm_out_full = self.add_norm(self.glu(x_dropped), d_selected)
        return lstm_out_full


# ==============================================================================
# 6. Temporal Attention Components
# ==============================================================================

class InterpretableMultiHeadAttention(nn.Module):
    """Interpretable Multi-Head Self-Attention."""

    def __init__(self, n_head, d_model, dropout=0.0):
        super().__init__()
        self.n_head = n_head
        self.d_k = d_model // n_head
        self.d_v = self.d_k
        self.d_model = d_model

        self.qs_layers = nn.ModuleList(
            [nn.Linear(d_model, self.d_k, bias=False) for _ in range(n_head)]
        )
        self.ks_layers = nn.ModuleList(
            [nn.Linear(d_model, self.d_k, bias=False) for _ in range(n_head)]
        )

        self.vs_layer = nn.Linear(d_model, self.d_v, bias=False)
        self.softmax = nn.Softmax(dim=-1)
        
        self.w_o = nn.Linear(self.d_v, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, q, k, v, mask=None):
        B, T, H = q.shape
        heads = []
        attns = []

        # Force FP32 computation to maintain stability and prevent NaN gradients
        amp_ctx = torch.cuda.amp.autocast(enabled=False) if q.is_cuda else torch.autocast("cpu", enabled=False)

        with amp_ctx:
            vs = self.vs_layer(v).float()

            for i in range(self.n_head):
                qs = self.qs_layers[i](q).float()
                ks = self.ks_layers[i](k).float()

                scores = torch.matmul(qs, ks.transpose(-2, -1)) / math.sqrt(self.d_k)

                if mask is not None:
                    scores = scores.masked_fill(mask == 0, -1e4)

                attn_weights_raw = self.softmax(scores)
                attns.append(attn_weights_raw)

                attn_weights_dropped = self.dropout(attn_weights_raw)
                head = torch.matmul(attn_weights_dropped, vs)
                heads.append(head)

        if self.n_head > 1:
            outputs = torch.stack(heads, dim=0).mean(dim=0)
        else:
            outputs = heads[0]

        outputs = self.w_o(outputs)
        outputs = self.dropout(outputs)

        attn_weights_out = torch.stack(attns, dim=1)
        final_step_attns = attn_weights_out[:, :, -1, :]
        t_weights = final_step_attns.mean(dim=1)

        return outputs, t_weights


class TemporalAttentionAggregator(nn.Module):
    """Temporal Attention Aggregator with Causal Self-Attention."""

    def __init__(self, hidden_size, num_heads, dropout=0.1):
        super().__init__()
        self.enrichment = GatedResidualNetwork(
            hidden_size, hidden_size, hidden_size, dropout, context_size=hidden_size
        )
        self.attention = InterpretableMultiHeadAttention(
            num_heads, hidden_size, dropout
        )
        self.attn_dropout = nn.Dropout(dropout)
        self.glu = GLU(hidden_size)
        self.add_norm = AddAndNorm(hidden_size)
        self.output = GatedResidualNetwork(
            hidden_size, hidden_size, hidden_size, dropout
        )

    @staticmethod
    def _causal_mask(t: int, device: torch.device) -> torch.Tensor:
        return torch.tril(torch.ones(t, t, device=device)).view(1, t, t)

    def forward(self, lstm_full_out, static_enrich):
        # 1. Context enrichment
        enriched_sequence = self.enrichment(lstm_full_out, context=static_enrich)
        
        # 2. Compute lower triangular causal mask
        _, T, _ = enriched_sequence.shape
        causal_mask = self._causal_mask(T, enriched_sequence.device)
        
        # 3. Causal self-attention interaction
        attn_out, t_weights = self.attention(
            enriched_sequence,
            enriched_sequence,
            enriched_sequence,
            mask=causal_mask,
        )
        attn_out = self.attn_dropout(attn_out)
        
        # 4. Gated aggregation and residual
        x = self.glu(attn_out)
        x = self.add_norm(x, enriched_sequence)
        
        # 5. Position-wise Feedforward Network
        output = self.output(x)
        
        return output, t_weights


# ==============================================================================
# 7. Prediction Head
# ==============================================================================

class Head(nn.Module):
    """Forecasting Head supporting Quantile Interval Predictions."""

    def __init__(
        self,
        in_channels: int,
        hidden_size: int,
        quantiles: list[float] = None,
    ):
        super().__init__()
        self.glu = GLU(in_channels, hidden_size)
        self.add_norm = AddAndNorm(hidden_size)

        if quantiles is None:
            quantiles = [0.1, 0.5, 0.9]
        self.register_buffer(
            "quantiles",
            torch.tensor(list(quantiles), dtype=torch.float32),
        )
        self.n_quantiles = len(quantiles)
        self.dense = nn.Linear(hidden_size, self.n_quantiles)

    def forward(self, x, x_skip):
        x = self.add_norm(self.glu(x), x_skip)
        output = self.dense(x)  
        return output


# ==============================================================================
# 8. Main Model Architecture (STARM)
# ==============================================================================

class STARMModel(nn.Module):
    """Spatiotemporal Attentive Runoff Model (STARM)."""

    def __init__(self, config):
        super().__init__()
        hs = config["hidden_dim"]
        dr = config["dropout"]
        nh = config["num_heads"]

        quantiles = config.get("quantiles", [0.1, 0.5, 0.9])

        self.input_trans = PhysicsInformedFeatureEncoder(hs, config)
        self.static_encoder = StaticCovariateEncoder(
            self.input_trans.num_static_features, hs, dr
        )
        self.dynamic_vsn = VariableSelectionNetwork(
            self.input_trans.num_dynamic_features, hs, dr, context_size=hs
        )
        self.sequence_encoder = SequenceEncoder(hs, hs)
        self.aggregator = TemporalAttentionAggregator(hs, nh, dr)
        self.head = Head(
            hs,
            hs,
            quantiles=quantiles,
        )

    def forward(self, x_dynamic, x_static, return_weights: bool = False):
        # 1. Physical feature extraction (CNNs)
        d_feat, s_feat = self.input_trans(x_dynamic, x_static)
        
        # 2. Static feature encoding and environment initialization
        cs, ce, ch, cc, s_weights = self.static_encoder(s_feat)
        
        # 3. Dynamic factor channel-level filtering
        d_selected, d_weights = self.dynamic_vsn(d_feat, context=cs)
        
        # 4. LSTM sequence state extraction
        lstm_out_full = self.sequence_encoder(d_selected, ch, cc)
        
        # 5. Gated time-step selective adaptive aggregation
        final_seq, t_weights = self.aggregator(
            lstm_full_out=lstm_out_full, static_enrich=ce
        )
        
        # 6. Extract the state of the final moment and predict
        final_vec = final_seq[:, -1, :]
        
        # Pass the original lstm_out to the prediction head to form a perfect time-skip residual
        quantiles = self.head(final_vec, lstm_out_full[:, -1:, :])

        if not return_weights:
            return quantiles, (s_weights, d_weights, t_weights)

        static_weights = s_weights
        if static_weights.dim() == 3 and static_weights.shape[1] == 1:
            static_weights = static_weights.squeeze(1)

        return {
            "quantiles": quantiles,
            "dynamic_weights": d_weights,
            "static_weights": static_weights,
            "temporal_weights": t_weights,
        }


# ==============================================================================
# Public factory API (kept compatible with existing pipelines)
# ==============================================================================

def STARM(config: Dict[str, Any]):
    """Create a STARM model instance."""
    return STARMModel(config)


def build_model_config(
    registry: Any,
    config: Dict[str, Any],
    *,
    dyn_channels_override: int | None = None,
) -> Dict[str, Any]:
    """Build a `STARM`-ready `model_config` dict."""

    model_cfg = config.get("model", {})
    quantiles = model_cfg.get("quantiles", [0.1, 0.5, 0.9])

    dyn_vars = registry.get_dynamic_vars()
    dyn_channels = len(dyn_vars)
    if dyn_channels_override is not None:
        dyn_channels = int(dyn_channels_override)

    model_config = {
        "window_size": model_cfg["window_size"],
        "seq_length": model_cfg["seq_length"],
        "hidden_dim": model_cfg["hidden_dim"],
        "num_heads": model_cfg["num_heads"],
        "num_layers": model_cfg["num_layers"],
        "dropout": model_cfg["dropout"],
        "patch_stride": model_cfg.get("patch_stride", 3),
        "img_size": (model_cfg["window_size"], model_cfg["window_size"]),
        "dynamic_channels": dyn_channels,
        "dyn_channels": dyn_channels,
        "dyn_vars": dyn_vars,
        "static_channels": len(registry.get_static_vars()),
        "static_groups": registry.get_static_groups(),
        "static_cat_indices": registry.get_categorical_indices(),
        "static_cat_counts": registry.get_categorical_cardinalities(),
        "dyn_group_indices": registry.get_dynamic_group_indices(),
        "physical_groups": registry.get_physical_groups(),
        "quantiles": quantiles,
    }

    return model_config


def is_model_available() -> bool:
    return True


__all__ = [
    "STARM",
    "build_model_config",
    "is_model_available",
]
