import torch
from model.cnn_model import EmotionCNN

model = EmotionCNN()

dummy_input = torch.randn(1, 1, 48, 48)
output = model(dummy_input)

print(output.shape)
