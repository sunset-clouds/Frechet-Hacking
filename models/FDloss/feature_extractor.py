import torch
from torch import nn

from models.FDloss.registry import get_extractor_config
from models.FDloss.utils import build_feature_extractor_model, extract_embeddings


class FeatureExtractor(nn.Module):
    def __init__(self, extractor_name):
        super(FeatureExtractor, self).__init__()
        self.extractor_name = extractor_name
        self.config = get_extractor_config(extractor_name)
        self.extractor = build_feature_extractor_model(self.config)
        self.feat_dim = self.config.feat_dim
        self.pool_type = self.config.pool_type

        for param in self.parameters():
            param.requires_grad = False

    def forward(self, x):
        self.eval()
        return extract_embeddings(self.extractor, x, self.pool_type)
