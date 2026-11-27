
import torch
import torch.nn as nn
import torch.nn.functional as F

from torchvision import models
from torchvision.models import VGG16_BN_Weights, VGG16_Weights
# from .attention import MultiHeadAttention



class VGG16_bn(nn.Module):

    # def __init__(
    #     self, 
    #     num_classes=10, 
    #     dropout:float=0.2
    # ):
    #     super(VGG16, self).__init__()
    #     self.num_cnn_kernels = 512
    #     self.final_feature_map = None
    #     self.in_channels = 3
    #     self.model = models.vgg16_bn(pretrained=True)
    #     self.num_cnn_filters = 512
        
    # def forward(self, x):
    #     out = self.model(x)
    #     return out

    def __init__(
        self, 
        num_classes=10,
        dropout:float=0.2,
        min = 0,
        max = 10
    ):
        super(VGG16, self).__init__()
        self.final_feature_map = None
        self.in_channels = 3
        self.min = min
        self.max = max
        # self.features = nn.Sequential(
        #     nn.Conv2d(self.in_channels, 64, kernel_size=3, stride=1, padding=1),
        #     nn.ReLU(inplace=True),
        #     nn.BatchNorm2d(64),
        #     nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
        #     nn.BatchNorm2d(64),
        #     nn.ReLU(inplace=True), 
        #     nn.MaxPool2d(kernel_size=2, stride=2),
        #     nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
        #     nn.BatchNorm2d(128),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
        #     nn.BatchNorm2d(128),
        #     nn.ReLU(inplace=True),
        #     nn.MaxPool2d(kernel_size=2, stride=2),
        #     nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
        #     nn.BatchNorm2d(256),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
        #     nn.BatchNorm2d(256),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
        #     nn.BatchNorm2d(256),
        #     nn.ReLU(inplace=True),
        #     nn.MaxPool2d(kernel_size = 2, stride = 2),
        #     nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
        #     nn.BatchNorm2d(512),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
        #     nn.BatchNorm2d(512),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
        #     nn.BatchNorm2d(512),
        #     nn.ReLU(inplace=True),
        #     nn.MaxPool2d(kernel_size=2, stride=2),
        #     nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
        #     nn.BatchNorm2d(512),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
        #     nn.BatchNorm2d(512),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
        #     nn.BatchNorm2d(512),
        #     nn.ReLU(inplace=True),
        #     nn.MaxPool2d(kernel_size=2, stride=2)
        # )
        self.features = models.vgg16_bn(weights=VGG16_BN_Weights.IMAGENET1K_V1).features
        self.avgpool = nn.AdaptiveAvgPool2d(output_size=(7,7))
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(True),
            nn.Dropout(p=dropout),
            nn.Linear(4096, num_classes)
        )
        # self.softmax = nn.Softmax(dim=1)

    def normalize(self, x):

        feature_maps_min = x.min(dim=-1, keepdim=True)[0].min(dim=-2, keepdim=True)[0]
        feature_maps_max = x.max(dim=-1, keepdim=True)[0].max(dim=-2, keepdim=True)[0]
        normalized_feature_maps = (x - feature_maps_min) / (feature_maps_max - feature_maps_min + 1e-5)

        normalized_feature_maps = self.min + normalized_feature_maps * (self.max - self.min)


        return normalized_feature_maps
    
    def forward(self, x):
        features_out = self.features(x) # (batch_size, 512, 7, 7)
        out = self.avgpool(features_out)
        out = torch.flatten(out, 1)
        out = self.classifier(out)
        # out = self.softmax(out)
        return out, features_out


class VGG16(nn.Module):

    def __init__(
        self, 
        num_classes=10,
        freeze=False,
        pretrained=True,
    ):
        super(VGG16, self).__init__()
        weights = VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        og_vgg = models.vgg16(weights=weights)

        self.features = og_vgg.features
        self.avgpool = og_vgg.avgpool
        self.classifier = og_vgg.classifier
        self.classifier[6] = nn.Linear(self.classifier[6].in_features, num_classes)
        
        # freezing the weights of the classifier
        if freeze:
            for param in self.classifier.parameters():
                param.requires_grad = False

    # def normalize(self, x):

    #     feature_maps_min = x.min(dim=-1, keepdim=True)[0].min(dim=-2, keepdim=True)[0]
    #     feature_maps_max = x.max(dim=-1, keepdim=True)[0].max(dim=-2, keepdim=True)[0]
    #     normalized_feature_maps = (x - feature_maps_min) / (feature_maps_max - feature_maps_min + 1e-5)

    #     normalized_feature_maps = self.min + normalized_feature_maps * (self.max - self.min)


    #     return normalized_feature_maps
    
    def forward(self, x):
        features_out = self.features(x) # (batch_size, 512, 7, 7)
        out = self.avgpool(features_out)
        out = torch.flatten(out, 1)
        out = self.classifier(out)
        # out = self.softmax(out)
        return out, features_out

class VGG16_attention(nn.Module):

    def __init__(
        self, 
        num_classes=10
    ):
        super(VGG16_attention, self).__init__()
        og_vgg = models.vgg16(weights=VGG16_Weights.IMAGENET1K_V1)

        self.features = og_vgg.features
        self.avgpool = og_vgg.avgpool
        self.classifier = og_vgg.classifier
        self.classifier[6] = nn.Linear(self.classifier[6].in_features, num_classes)
        self.attention = AttentionOverFilters2()
    

    
    def forward(self, x):
        features_out = self.features(x) # (batch_size, 512, 7, 7)
        
        flat_features = torch.flatten(features_out, 1)
        attn_out = self.attention(flat_features) # attn_out -> (batch_size, 512)

        attn_rep = attn_out.unsqueeze(-1).unsqueeze(-1)  # Add two dimensions at the end
        
        # Expand to (batch_size, 512, 7, 7)
        attn_rep = attn_rep.expand(-1, -1, 7, 7)
        
        attn_features_out = features_out * attn_rep
        out = self.avgpool(attn_features_out)
        out = torch.flatten(out, 1)
        out = self.classifier(out)
        # out = self.softmax(out)
        return out, attn_out

class AttentionOverFilters2(nn.Module):
    def __init__(self):
        super(AttentionOverFilters2, self).__init__()
        self.l1 = nn.Linear(512 * 7 * 7, 512)
        self._sigmoid = nn.Sigmoid()
    
    def forward(self, X):
        out = self.l1(X)
        out = self._sigmoid(out)
        return out # (batch_size, 512)

    

class VGG16Student(nn.Module):

    def __init__(self, num_classes=10):
        super(VGG16Student, self).__init__()
        self.final_feature_map = None
        self.layer1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU()
        )
        self.layer2 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(), 
            nn.MaxPool2d(kernel_size = 2, stride = 2)
        )
        self.layer3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU()
        )
        self.layer4 = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = 2, stride = 2)
        )
        self.layer5 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU()
        )
        self.layer6 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU()
        )
        self.layer7 = nn.Sequential(
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = 2, stride = 2)
        )
        self.layer8 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU()
        )
        self.layer9 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU()
        )
        self.layer10 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = 2, stride = 2)
        )
        self.layer11 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU()
        )
        self.layer12 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU()
        )
        self.layer13 = nn.Sequential(
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = 2, stride = 2)
        ) # input: batch_size x 512 x 7 x 7, output: batch_size x 512 x 1
        self.fc_over_kernels = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(49, 1),
            nn.ReLU()
        ) # input: batch_size x 512 x 7 x 7, output: batch_size x 512 x 1)    
        self.fc = nn.Sequential(
            nn.Linear(512, num_classes),
            nn.Softmax(dim=1)
        ) # input: batch_size x 512 x 1, output: batch_size x 512 x 1
        
    def forward(self, x):
        out = self.layer1(x)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)
        out = self.layer5(out)
        out = self.layer6(out)
        out = self.layer7(out)
        out = self.layer8(out)
        out = self.layer9(out)
        out = self.layer10(out)
        out = self.layer11(out)
        out = self.layer12(out)
        out = self.layer13(out)
        out = out.reshape(out.size(0), out.size(1), -1)
        out = self.fc_over_kernels(out) # batch_size x 512 x 1
        self.final_feature_map = out
        out = out.reshape(out.size(0), -1)
        out = self.fc(out)
        return out


class VGG16Student2(nn.Module):

    def __init__(
        self, 
        num_classes=10, 
        dropout:float=0.2
    ):
        super(VGG16Student2, self).__init__()
        self.num_cnn_kernels = 512
        self.final_feature_map = None
        self.in_channels = 3
        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.BatchNorm2d(64),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True), 
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size = 2, stride = 2),
            nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d(output_size=(7,7))
        
        # linear layers over CNN kernels
        # input: batch_size x 512 x 7 x 7, output: batch_size x 512 x 1
        self.fc_over_kernels = nn.ModuleList()
        for _ in range(self.num_cnn_kernels):
            self.fc_over_kernels.append(
                nn.Sequential(
                    nn.Linear(7*7, 1),
                    nn.Sigmoid() # this makes value for each filter between 0 and 1
                )
            ) # input: batch_size x 512 x 49, output: batch_size x 512 x 1)
        # end for
        
        # classifier
        # input: batch_size x 512 x 1, output: batch_size x 512 x 1
        # self.fc = nn.Linear(512, num_classes)
        self.fc = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(True),
            nn.Dropout(p=dropout),
            nn.Linear(4096, num_classes)
        )
        # self.softmax = nn.Softmax(dim=1)
        
    def forward(self, x):
        out = self.features(x)
        out = self.avgpool(out)
        out = out.reshape(out.size(0), out.size(1), -1) # batch_size x 512 x 49
        _out_list = list()
        for k_i, layer in enumerate(self.fc_over_kernels):
            _out = out[:,k_i,:] # batch_size x 1 x 49
            _out = layer(_out) # batch_size x 512 x 1
            _out_list.append(_out)
        # end for
        # batch_size x 512 x 49->batch_size x 512 x 1
        bias = torch.cat(_out_list, dim=-1) # batch_size x 512
        self.final_feature_map = bias
        bias = bias.unsqueeze(-1).expand(-1,-1,7*7) # batch_size x 512 x 49
        bias = torch.flatten(bias, 1)
        out = torch.flatten(out, 1) # batch_size x 512*49
        out = out+bias
        out = self.fc(out)
        # out = self.softmax(out)

        # TODO: residual weights?
        return out

class ScaledSigmoid(nn.Module):
    def __init__(self, slope=1.0):
        super(ScaledSigmoid, self).__init__()
        self.slope = slope

    def forward(self, x):
        return torch.sigmoid(x * self.slope)

class AttentionOverFilters(nn.Module):
    def __init__(self, num_filters=512, slope=1):
        super(AttentionOverFilters, self).__init__()
        self.global_avg_pool = nn.AdaptiveAvgPool2d(1)
        self.attention = nn.Sequential(
            nn.Linear(num_filters, 512),  # You can adjust the size and layers
            nn.ReLU(),
            nn.Linear(512, num_filters),
            ScaledSigmoid(slope = slope) # This should make each filter weight between 0 or 1
        )

    def forward(self, x):
        # x shape: [batch, num_filters, H, W]
        batch, num_filters, H, W = x.shape
        
        # Global Average Pooling
        pooled = self.global_avg_pool(x).view(batch, num_filters)
        
        # Attention weights
        weights = self.attention(pooled) # weights: batch x num_filters
        # weights = round(weights)
        # Apply attention weights
        # out = pooled * weights
        # TODO: out = x * expanded_weights # expanded_weights: batch x num_filters x 7 x 7
        rep_weights = weights.unsqueeze(-1).unsqueeze(-1)
        rep_weights = rep_weights.repeat(1, 1, H, W)
        out = x * rep_weights
        return out, weights

class VGG16Student3(nn.Module):

    def __init__(
        self, 
        num_classes=10, 
        slope = 2,
        dropout:float=0.2
    ):
        super(VGG16Student3, self).__init__()
        self.num_cnn_kernels = 512
        # self.final_feature_map = None
        self.feature_for_sparsity = None
        self.attn_weights = None
        self.in_channels = 3
        # self.features = nn.Sequential(
        #     nn.Conv2d(self.in_channels, 64, kernel_size=3, stride=1, padding=1),
        #     nn.ReLU(inplace=True),
        #     nn.BatchNorm2d(64),
        #     nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
        #     nn.BatchNorm2d(64),
        #     nn.ReLU(inplace=True), 
        #     nn.MaxPool2d(kernel_size=2, stride=2),
        #     nn.Conv2d(64, 128, kernel_size=3, stride=1, padding=1),
        #     nn.BatchNorm2d(128),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(128, 128, kernel_size=3, stride=1, padding=1),
        #     nn.BatchNorm2d(128),
        #     nn.ReLU(inplace=True),
        #     nn.MaxPool2d(kernel_size=2, stride=2),
        #     nn.Conv2d(128, 256, kernel_size=3, stride=1, padding=1),
        #     nn.BatchNorm2d(256),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
        #     nn.BatchNorm2d(256),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(256, 256, kernel_size=3, stride=1, padding=1),
        #     nn.BatchNorm2d(256),
        #     nn.ReLU(inplace=True),
        #     nn.MaxPool2d(kernel_size = 2, stride = 2),
        #     nn.Conv2d(256, 512, kernel_size=3, stride=1, padding=1),
        #     nn.BatchNorm2d(512),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
        #     nn.BatchNorm2d(512),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
        #     nn.BatchNorm2d(512),
        #     nn.ReLU(inplace=True),
        #     nn.MaxPool2d(kernel_size=2, stride=2),
        #     nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
        #     nn.BatchNorm2d(512),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
        #     nn.BatchNorm2d(512),
        #     nn.ReLU(inplace=True),
        #     nn.Conv2d(512, 512, kernel_size=3, stride=1, padding=1),
        #     nn.BatchNorm2d(512),
        #     nn.ReLU(inplace=True),
        #     nn.MaxPool2d(kernel_size=2, stride=2)
        # )
        self.features = models.vgg16_bn(weights=VGG16_BN_Weights.IMAGENET1K_V1).features
        self.avgpool = nn.AdaptiveAvgPool2d(output_size=(7,7))
        
        # linear layers over CNN kernels
        # input: batch_size x 512 x 7 x 7, output: batch_size x 512 x 1

        self.attention = AttentionOverFilters(self.num_cnn_kernels, slope = slope)
        
        self.fc = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(),
            nn.Linear(4096, num_classes),
        )
        # self.softmax = nn.Softmax(dim=1)
        
    def forward(self, x):
        out = self.features(x)
        out = self.avgpool(out) # batch_size x num_filters x 7 x 7
        # self.feature_for_sparsity = out.view(out.size(0), -1)
        out, weights = self.attention(out) # batch_size x num_filters
        # self.final_feature_map = weights
        # out = out + out2 # Residual connection
        # out = out * out2
        self.attn_weights = weights
        out = out.view(out.size(0), -1)
        out = self.fc(out)
        return out


class VGG16WithAttention(nn.Module):

    def __init__(
        self, 
        num_classes=10, 
        dropout:float=0.2
    ):
        super(VGG16WithAttention, self).__init__()
        self.num_cnn_kernels = 512
        self.final_feature_map = None
        self.in_channels = 3
        self.features = models.vgg16_bn(weights=VGG16_BN_Weights.IMAGENET1K_V1).features
        self.num_cnn_filters = 512
        self.att_layer = MultiHeadAttention(
            hidden_size=7*7,
            num_heads=1,
            attn_drop=dropout,
            out_drop=dropout
        )
        self.avgpool = nn.AdaptiveAvgPool2d(output_size=(7,7))
        self.fc = nn.Sequential(
            nn.Linear(512 * 7 * 7, 4096),
            nn.ReLU(True),
            nn.Dropout(p=dropout),
            nn.Linear(4096, num_classes)
        )
        
    def forward(self, x):
        out = self.features(x)
        out = self.avgpool(out)
        out = out.reshape(out.size(0), out.size(1), -1) # batch_size x 512 x 49
        out, attn = self.att_layer(out) # attn: batch_size x 1 x 512 x 512
        self.final_feature_map = torch.squeeze(
            torch.mean(
                attn,
                dim=-1, 
                keepdim=False
            ) # attn: batch_size x 512
            , dim=1
        )
        out = torch.flatten(out, 1)
        out = self.fc(out)
        return out
