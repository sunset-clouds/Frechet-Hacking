


class FeatureExtractor(nn.Module):
    def __init__(self, extractor_name):
        super(FeatureExtractor, self).__init__() 
        self.extractor_name = extractor_name

        if self.extractor_name == "Inception-v3":
            ''' build the model and load the model parameters.
            If there are any configuration parameters here, 
            please refer to https://github.com/sunset-clouds/Rollout-Aware-Reconstruction/blob/main/models/llamagen/registry.py. 
            Please do not put these parameters or the extractor paths into config.py.
            
            '''
        elif self.extractor_name == "ConvNeXt-v2":
            pass


    def forward(self, x):
        
        '''
        When transforming an image into a feature embedding, 
        the embedding extraction procedure should vary 
        depending on the feature extractor being used. 
        (use self.extractor_name)
        '''
        pass