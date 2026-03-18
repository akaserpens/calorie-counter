import timm
import torch
import torch.nn as nn
from transformers import AutoModel

class TextOnlyModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.inner_model = AutoModel.from_pretrained(config.TEXT_MODEL_NAME)
        
        self.proj = nn.Linear(self.inner_model.config.hidden_size, config.HIDDEN_DIM)

        self.regression = nn.Sequential(
            nn.Linear(config.HIDDEN_DIM, config.HIDDEN_DIM // 2),   
            nn.LayerNorm(config.HIDDEN_DIM // 2),         
            nn.ReLU(),                           
            nn.Dropout(0.15),
            nn.Linear(config.HIDDEN_DIM // 2, config.HIDDEN_DIM // 4),         
            nn.ReLU(),                                               
            nn.Linear(config.HIDDEN_DIM // 4, 1) 
        )

    def forward(self, input_ids, attention_mask, **kwargs):
        text_features = self.inner_model(input_ids, attention_mask).last_hidden_state[:,  0, :]

        text_emb = self.proj(text_features)
        
        output = self.regression(text_emb)
        return output
    
class ImageOnlyModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.inner_model = timm.create_model(
            config.IMAGE_MODEL_NAME,
            pretrained=True,
            num_classes=0 
        )
        
        self.proj = nn.Linear(self.inner_model.num_features, config.HIDDEN_DIM)

        self.regression = nn.Sequential(
            nn.Linear(config.HIDDEN_DIM, config.HIDDEN_DIM // 2),   
            nn.LayerNorm(config.HIDDEN_DIM // 2),         
            nn.ReLU(),                           
            nn.Dropout(0.15),
            nn.Linear(config.HIDDEN_DIM // 2, config.HIDDEN_DIM // 4),         
            nn.ReLU(),                                               
            nn.Linear(config.HIDDEN_DIM // 4, 1) 
        )

    def forward(self, image, **kwargs):
        features = self.inner_model(image)

        emb = self.proj(features)
        
        output = self.regression(emb)
        return output

class MultimodalModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.text_model = AutoModel.from_pretrained(config.TEXT_MODEL_NAME)
        self.image_model = timm.create_model(
            config.IMAGE_MODEL_NAME,
            pretrained=True,
            num_classes=0 
        )
        
        self.text_proj = nn.Linear(self.text_model.config.hidden_size, config.HIDDEN_DIM // 2)
        self.img_proj = nn.Linear(self.image_model.num_features, config.HIDDEN_DIM // 2)


        self.regression = nn.Sequential(
            nn.Linear(config.HIDDEN_DIM, config.HIDDEN_DIM // 2),   
            nn.LayerNorm(config.HIDDEN_DIM // 2),         
            nn.ReLU(),                           
            nn.Dropout(0.15),
            nn.Linear(config.HIDDEN_DIM // 2, config.HIDDEN_DIM // 4),         
            nn.ReLU(),                                               
            nn.Linear(config.HIDDEN_DIM // 4, 1) 
        )

    def forward(self, input_ids, attention_mask, image, **kwargs):
        text_features = self.text_model(input_ids, attention_mask).last_hidden_state[:,  0, :]
        img_features = self.image_model(image)

        text_emb = self.text_proj(text_features)
        img_emb = self.img_proj(img_features)

        fused_emb = torch.cat([text_emb, img_emb], dim=1)
        
        output = self.regression(fused_emb)
        return output