# AlexNet model
<img width="805" height="1092" alt="image" src="https://github.com/user-attachments/assets/a7fc3866-a07f-41ad-acbf-518b996e61e7" />

`model.py` assembles the AlexNet components into a trainable PyTorch
classifier. It includes the five convolutional layers, ReLU activations,
local response normalization, overlapping max pooling, adaptive pooling,
and the three-layer classifier with dropout.

The model accepts RGB images in NCHW format. A 224x224 input follows the
standard AlexNet feature-map dimensions; adaptive pooling also allows other
input sizes that remain large enough for the convolution and pooling layers.
The output contains raw class logits (no softmax), so it can be passed directly
to `torch.nn.CrossEntropyLoss`.

```python
import torch
from alexnet import AlexNet

model = AlexNet(num_classes=1000)
images = torch.randn(2, 3, 224, 224)
logits = model(images)  # (2, 1000)
```

For training, provide a labeled image dataset and use the model with a
classification loss and optimizer:

```python
criterion = torch.nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)

model.train()
optimizer.zero_grad()
loss = criterion(model(images), labels)
loss.backward()
optimizer.step()
```

This is an architecture implementation with randomly initialized weights; it
does not include pretrained weights or an ImageNet data pipeline.
