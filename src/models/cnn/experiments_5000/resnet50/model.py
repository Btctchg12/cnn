# This file defines a ResNet50-based CNN classifier for the 5000-sample experiment.
# Since the input satellite images may have more or fewer than the standard 3 RGB channels,
# the first convolutional layer of ResNet50 is adapted to match the actual number of input channels.
# The final fully connected layer is also replaced so the model can classify images into the
# required number of cluster classes.

import torch
import torch.nn as nn

from torchvision.models import resnet50, ResNet50_Weights


def adapt_first_conv_for_multichannel(conv_layer, in_channels):
    old_weight = conv_layer.weight.data

    out_channels = conv_layer.out_channels
    kernel_size = conv_layer.kernel_size
    stride = conv_layer.stride
    padding = conv_layer.padding
    bias = conv_layer.bias is not None

    # Create a new first convolution layer that accepts the required number of input channels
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
            # For multi-channel input, initialize each channel using the average RGB weight
            mean_weight = old_weight.mean(dim=1, keepdim=True)
            new_weight = mean_weight.repeat(1, in_channels, 1, 1)

            # Scale the weights to keep the overall activation size similar to the original model
            new_weight = new_weight * (3.0 / in_channels)
            new_conv.weight.copy_(new_weight)

        else:
            # For fewer than 3 channels, keep only the needed pretrained input channels
            new_conv.weight.copy_(old_weight[:, :in_channels, :, :])

    return new_conv


class ResNet50Classifier(nn.Module):
    def __init__(self, in_channels, num_classes=3, pretrained=True):
        super(ResNet50Classifier, self).__init__()

        # Use pretrained ImageNet weights if pretrained=True
        if pretrained:
            weights = ResNet50_Weights.DEFAULT
        else:
            weights = None

        self.model = resnet50(weights=weights)

        # Replace the first conv layer so ResNet50 can accept satellite image channels
        self.model.conv1 = adapt_first_conv_for_multichannel(
            self.model.conv1,
            in_channels=in_channels,
        )

        # Replace the final classification layer for our cluster classes
        self.model.fc = nn.Linear(
            self.model.fc.in_features,
            num_classes,
        )

    def forward(self, x):
        return self.model(x)


if __name__ == "__main__":
    # Quick test to make sure the model can be created with 8 input channels
    model = ResNet50Classifier(
        in_channels=8,
        num_classes=3,
        pretrained=False,
    )

    print(model)
    print("ResNet50Classifier model created successfully.")