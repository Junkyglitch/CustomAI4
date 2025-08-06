import torch
import torch.nn as nn 

class VectorFieldLayer(nn.Module):
    def __init__ (self, state_dim):
        super().__init__()
        self.W = nn.Parameter(torch.randn(state_dim, state_dim))
        self.B = nn.Parameter(torch.randn(state_dim))

    def forward(self, state):
        direction = torch.matmul(state, self.W ) + self.B
        norm = torch.norm(direction, dim=-1, keepdim=True) + 1e-6
        direction_unit = direction / norm
        magnitude = torch.sigmoid(torch.sum(direction, dim=-1, keepdim=True))
        return state + direction_unit * magnitude

class WorldModel(nn.Module):
    def __init__(self, state_dim, steps=5):
        super().__init__()
        self.steps = steps
        self.vector_layer = VectorFieldLayer(state_dim)

    def forward(self, state):
        for _ in range(self.steps):
            state = self.vector_layer(state)
        return state
    
initial_state = torch.randn(3, 3)
model = WorldModel(state_dim=3, steps=10)
final_state = model(initial_state)
print("initial state: ", initial_state)
print("final state:", final_state)