from torch import nn

class Network(nn.Module):
    """Each row is one snapshot. Flatten in chronological order."""
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.steps = 1 if mode == 'single' else 6
        width = 32 if mode == 'small' else 64
        self.layers = nn.Sequential(
            nn.Linear(19*self.steps,width), nn.SiLU(),
            nn.Linear(width,32), nn.SiLU())
        self.head = nn.Linear(32,2)

    def encode(self,x):
        if self.mode in ('no_traffic','no_ship'):
            x=x.clone()
            if self.mode=='no_traffic':
                x[:,:,14:]=0
            else:
                x[:,:,10:13]=0
        return self.layers(x[:,-self.steps:].flatten(1))

    def forward(self,x):
        return self.head(self.encode(x))
