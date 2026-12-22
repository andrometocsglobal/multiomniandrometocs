"""multiomniandrometocs: Kumaran Kanniappan's omnidimensional formulas (AP, GP, HP, geometry),
multi-omnidimensional segments and hybrid data structures and algorithms. Andrometocs.

    import multiomniandrometocs as mo
    mo.ap_omni_sum(3, 2, n=2, d=3, p=2)          # 968, exact
    m = mo.MultiOmni.from_values(values)          # raw values -> segments + exceptions
    m.range_sum(10, 5000, p=3)                    # three closed-form steps
"""
from .bridge import *          # noqa: F401,F403
from .ap import *              # noqa: F401,F403
from .gp import *              # noqa: F401,F403
from .hp import *              # noqa: F401,F403
from .geometry import *        # noqa: F401,F403
from .segment import OmniSegment, FAMILIES
from .multi import MultiOmni
from .omnifit import *         # noqa: F401,F403
from .dsa import *             # noqa: F401,F403
from .guarantees import GUARANTEES, WHERE_NORMAL_WINS, guarantee
from ._exact import bernoulli, powsum

__version__ = "0.1.1"
