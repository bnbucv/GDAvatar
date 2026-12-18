from train.dataset                      import (
        IMAvatarDataset,
        InstaDataset
)

from train.loss                         import (
        GDAvatarLoss,
        FlashAvatarLoss,
        GaussianAvatarsLoss,
        MonoGaussianAvatarLoss,
        SplattingAvatarLoss
)

from model.gdavatar                   import GDAvatar
from model.baseline.flashavatar         import FlashAvatar
from model.baseline.gaussianavatars     import GaussianAvatars
from model.baseline.monogaussianavatar  import MonoGaussianAvatar
from model.baseline.splattingavatar     import SplattingAvatar

DatasetCallbacks = {
    '4dface':                           IMAvatarDataset,
    'imavatar':                         IMAvatarDataset,
    'insta' :                           InstaDataset
}

ModelCallbacks = {
    'GDAvatar':                       GDAvatar,
    'FlashAvatar':                      FlashAvatar,
    'GaussianAvatars':                  GaussianAvatars,
    'MonoGaussianAvatar':               MonoGaussianAvatar,
    'SplattingAvatar':                  SplattingAvatar
}

LossCallbacks = {
    'GDAvatar':                       GDAvatarLoss,
    'FlashAvatar':                      FlashAvatarLoss,
    'GaussianAvatars':                  GaussianAvatarsLoss,
    'MonoGaussianAvatar':               MonoGaussianAvatarLoss,
    'SplattingAvatar':                  SplattingAvatarLoss
}