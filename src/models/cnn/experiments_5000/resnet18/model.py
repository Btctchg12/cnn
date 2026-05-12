# This file defines a ResNet18-based CNN classifier.
# Since the satellite image input has more channels than a normal RGB image,
# the first convolutional layer of ResNet18 is modified to accept multi-channel input.
# The final fully connected layer is also replaced so the model can classify images
# into the required cluster classes.

import torch
import torch.nn as nn

from torchvision.models import resnet18, ResNet18_Weights


def adapt_first_conv_for_multichannel(conv_layer, in_channels):
    # Get the original ResNet18 first-layer weights
    old_weight = conv_layer.weight.data

    out_channels = conv_layer.out_channels
    kernel_size = conv_layer.kernel_size
    stride = conv_layer.stride
    padding = conv_layer.padding
    bias = conv_layer.bias is not None

    # Create a new convolution layer with the required number of input channels
    new_conv = nn.Conv2d(
        in_channels=in_channels,
        out_channels=out_channels,
        kernel_size=kernel_size,
        stride=stride,
        padding=padding,
        bias=bias,
    )

    with torch.no_grad():
        if in_channels == 3:
            new_conv.weight.copy_(old_weight)

        elif in_channels > 3:
            # For multi-channel input, initialize new channels using the average RGB weights
            mean_weight = old_weight.mean(dim=1, keepdim=True)
            new_weight = mean_weight.repeat(1, in_channels, 1, 1)

            # Scale the weights so the overall input magnitude stays similar
            new_weight = new_weight * (3.0 / in_channels)
            new_conv.weight.copy_(new_weight)

    return new_conv


class ResNet18Classifier(nn.Module):
    def __init__(self, in_channels, num_classes=3, pretrained=True):
        super(ResNet18Classifier, self).__init__()

        # Load pretrained ImageNet weights if pretrained=True
        if pretrained:
            weights = ResNet18_Weights.DEFAULT
        else:
            weights = None

        self.model = resnet18(weights=weights)

        # Replace the first layer so ResNet18 can take satellite image channels
        self.model.conv1 = adapt_first_conv_for_multichannel(
            self.model.conv1,
            in_channels=in_channels,
        )

        # Replace the final layer for our cluster classification task
        self.model.fc = nn.Linear(
            self.model.fc.in_features,
            num_classes,
        )

    def forward(self, x):
        return self.model(x)


if __name__ == "__main__":
    # Quick test to make sure the model can be created successfully
    model = ResNet18Classifier(
        in_channels=8,
        num_classes=3,
        pretrained=False,
    )

    print(model)
    print("ResNet18Classifier model created successfully.")