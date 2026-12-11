try:
    import fbx
    _HAS_FBX = True
except ImportError:
    _HAS_FBX = False

if _HAS_FBX:
    from .animation import *
    from .material import *
    from .mesh import *
    from .parser import *
    from .skeleton import *
    from .skin import *
    from .texture import *
    from .keyframe import *