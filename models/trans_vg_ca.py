import torch
import torch.nn as nn
import torch.nn.functional as F
import math

# from pytorch_pretrained_bert.modeling import BertModel
from .visual_model.detr import build_detr
from .language_model.bert import build_bert
from .vl_transformer import build_vl_transformer
import copy
# from utils.box_utils import xywh2xyxy



class TransVG_ca(nn.Module):
    def __init__(self, args):
        super(TransVG_ca, self).__init__()

        hidden_dim = args.vl_hidden_dim
        divisor = 16 if args.dilation else 32

        self.num_visu_token = int((args.imsize / divisor) ** 2)
        self.num_text_token = args.max_query_len

        self.num_classes = 8

        self.visumodel = build_detr(args)
        self.textmodel = build_bert(args)

        num_total = self.num_visu_token + self.num_text_token + 1

        self.vl_pos_embed = nn.Embedding(num_total, hidden_dim)
        self.reg_token = nn.Embedding(1, hidden_dim)

        # Feature projection
        self.visu_proj = nn.Linear(
            self.visumodel.num_channels, hidden_dim
        )

        self.text_proj = nn.Linear(
            self.textmodel.num_channels, hidden_dim
        )

        # Multimodal fusion
        self.vl_transformer = build_vl_transformer(args)

        # ------------------------------------------------
        # Disease classification head
        # ------------------------------------------------

        self.cls_head = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, self.num_classes)
        )

        # Disease category embedding
        self.category_embed = nn.Embedding(
            self.num_classes, hidden_dim
        )

        # ------------------------------------------------
        # Category-conditioned localization head
        # ------------------------------------------------

        self.bbox_embed = MLP(
            hidden_dim * 2,
            hidden_dim,
            4,
            3
        )

    def forward(self, img_data, text_data):

        bs = img_data.tensors.shape[0]

        # 1. Visual backbone
        visu_mask, visu_src = self.visumodel(img_data)

        visu_src = self.visu_proj(visu_src)

        # 2. Language encoder
        text_fea = self.textmodel(text_data)

        text_src, text_mask = text_fea.decompose()

        assert text_mask is not None

        text_src = self.text_proj(text_src)

        # B x L x C -> L x B x C
        text_src = text_src.permute(1, 0, 2)

        text_mask = text_mask.flatten(1)

        # 3. Regression token
        tgt_src = self.reg_token.weight.unsqueeze(1).repeat(
            1, bs, 1
        )

        tgt_mask = torch.zeros(
            (bs, 1),
            dtype=torch.bool,
            device=tgt_src.device
        )

        # 4. Multimodal fusion
        vl_src = torch.cat(
            [tgt_src, text_src, visu_src],
            dim=0
        )

        vl_mask = torch.cat(
            [tgt_mask, text_mask, visu_mask],
            dim=1
        )

        vl_pos = self.vl_pos_embed.weight.unsqueeze(1).repeat(
            1, bs, 1
        )

        vg_hs, attn_output_weights = self.vl_transformer(
            vl_src, vl_mask, vl_pos
        )

        # 5. Fused multimodal representation
        vg_reg = vg_hs[0]

        vg_text = vg_hs[
            1:1 + self.num_text_token
        ]

        vg_visu = vg_hs[
            1 + self.num_text_token:
        ]

        # ------------------------------------------------
        # 6. Disease classification
        # ------------------------------------------------

        disease_logits = self.cls_head(vg_reg)

        # Soft category probabilities
        disease_probs = F.softmax(
            disease_logits, dim=-1
        )

        # Expected disease category embedding
        category_features = torch.matmul(
            disease_probs,
            self.category_embed.weight
        )

        # ------------------------------------------------
        # 7. Category-conditioned localization
        # ------------------------------------------------

        localization_features = torch.cat(
            [vg_reg, category_features],
            dim=-1
        )

        pred_box = self.bbox_embed(
            localization_features
        ).sigmoid()

        return {
            'pred_box': pred_box,
            'disease_logits': disease_logits,
            'disease_probs': disease_probs,
            'vg_visu': vg_visu,
            'vg_text': vg_text,
            'text_mask': text_mask,
            'attn_output_weights': attn_output_weights,
            'vg_reg': vg_reg,
            'vg_hs': vg_hs,
            'text_data': text_data
        }



class MLP(nn.Module):
    """ Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x
