from torch import nn


class Network(nn.Module):
    def __init__(self, inputs, width):
        super().__init__()
        self.gru = nn.GRU(inputs, width, batch_first=True)
        self.head = nn.Linear(width, 2)

    def forward(self, x):
        states, _ = self.gru(x)
        return self.head(states)
