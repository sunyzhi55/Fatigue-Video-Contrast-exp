# __all__ = ['a_function_1']     # 这样，在demo.py只能调用a_function_1方法

try:
    from models.EffientNet import *
except ImportError:
    pass
try:
    from models.Resnet import *
except ImportError:
    pass
try:
    from models.poolformer import *
except ImportError:
    pass
from models.get_model import *
try:
    from models.efficientvit import *
except ImportError:
    pass
try:
    from models.build_efficientVit import *
except ImportError:
    pass
try:
    from models.metaformer import *
except ImportError:
    pass

# MDFG 模型
from models.mdfg_models import HM_Net, DNN_Net

# MIGCN 模型
from models.migcn_models import MIGCN, MIRM, MIGCN_F, GCNLayer
