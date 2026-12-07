from pathlib import Path
import torch
from torch import nn
from torch.nn import functional as F

# Save/load files next to this script, regardless of the working directory
HERE = Path(__file__).resolve().parent

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.hidden = nn.LazyLinear(256)
        self.output = nn.LazyLinear(10)

    def forward(self, x):
        return self.output(F.relu(self.hidden(x)))

x = torch.arange(4)
torch.save(x, HERE / "x-file")

x2 = torch.load(HERE / "x-file")
print(x2)

y = torch.zeros(4)
torch.save([x,y], HERE / "x-files")
x2, y2 = torch.load(HERE / "x-files")
print(x2, y2)

mydict = {"x": x, "y": y}
torch.save(mydict, HERE / "mydict")
mydict2 = torch.load(HERE / "mydict")
print(mydict2)

net = MLP()
X = torch.randn(size=(2,20))
Y = net(X)
torch.save(net.state_dict(), HERE / "mlp.params")

clone = MLP()
clone.load_state_dict(torch.load(HERE / "mlp.params"))
clone.eval()
print(clone)

Y_clone = clone(X)
print(Y_clone == Y)