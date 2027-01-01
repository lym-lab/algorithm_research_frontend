from models import Restoration,PRESETS,torch,nn
class Fig2(Restoration):
 def __init__(self,widths,depth):
  PRESETS['study']=widths,depth
  super().__init__('study')
  self.stem=nn.Conv2d(1,widths[0],2,stride=2)
  self.head=nn.ConvTranspose2d(widths[0],1,2,stride=2)
  nn.init.zeros_(self.head.weight)
  nn.init.zeros_(self.head.bias)
