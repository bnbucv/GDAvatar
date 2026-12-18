from .gdavatar import GDAvatar
from .baseline.flashavatar          import FlashAvatar
from .baseline.gaussianavatars      import GaussianAvatars
from .baseline.monogaussianavatar   import MonoGaussianAvatar
from .baseline.splattingavatar      import SplattingAvatar

from typing import Union

ModelClass = Union[
    GDAvatar, FlashAvatar, SplattingAvatar, GaussianAvatars, MonoGaussianAvatar
]
