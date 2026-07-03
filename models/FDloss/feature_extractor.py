import torch
from torch import nn

from models.FDloss.registry import get_extractor_config
from models.FDloss.utils import build_feature_extractor_model, extract_embeddings


class FeatureExtractor(nn.Module):
    def __init__(self, extractor_name):
        super(FeatureExtractor, self).__init__()
        self.extractor_name = extractor_name
        self.config = get_extractor_config(extractor_name)

        if self.extractor_name == "Inception-v3":
            self.extractor = build_feature_extractor_model(self.config)
        elif self.extractor_name == "ConvNeXt-v2":
            self.extractor = build_feature_extractor_model(self.config)
        elif self.extractor_name == "DINOv2":
            self.extractor = build_feature_extractor_model(self.config)
        elif self.extractor_name == "MAE":
            self.extractor = build_feature_extractor_model(self.config)
        elif self.extractor_name == "SigLIP2":
            self.extractor = build_feature_extractor_model(self.config)
        elif self.extractor_name == "CLIP":
            self.extractor = build_feature_extractor_model(self.config)
        else:
            raise ValueError(f"Unsupported extractor_name: {self.extractor_name}")

        self.feat_dim = self.config.feat_dim
        self.pool_type = self.config.pool_type

        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x):
        self.eval()

        if self.extractor_name == "Inception-v3":
            return extract_embeddings(self.extractor, x, self.pool_type)
        elif self.extractor_name == "ConvNeXt-v2":
            return extract_embeddings(self.extractor, x, self.pool_type)
        elif self.extractor_name == "DINOv2":
            return extract_embeddings(self.extractor, x, self.pool_type)
        elif self.extractor_name == "MAE":
            return extract_embeddings(self.extractor, x, self.pool_type)
        elif self.extractor_name == "SigLIP2":
            return extract_embeddings(self.extractor, x, self.pool_type)
        elif self.extractor_name == "CLIP":
            return extract_embeddings(self.extractor, x, self.pool_type)

        raise ValueError(f"Unsupported extractor_name: {self.extractor_name}")
