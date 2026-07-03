
from models.FDloss.feature_extractor import FeatureExtractor
class FrechetLoss(nn.Module):
    def __init__(self, extractor_name, fd_loss_type):
        super(FrechetLoss, self).__init__() 

        self.extractor = FeatureExtractor(extractor_name=extractor_name)
        self.fd_loss_type = fd_loss_type

        if fd_loss_type == "queue":
            # build a FIFO queue 

    def forward(self, x):
        embeds = self.extractor(x) 

        if self.fd_loss_type == "ema":
            ## compute the fd loss
            return fd_loss
        
        elif self.fd_loss_type == "queue":
            ## compute the fd loss and updates the queue
            return fd_loss


