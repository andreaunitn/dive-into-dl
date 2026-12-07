from torch import nn
from d2l import torch as d2l


class Encoder(nn.Module): #@save
    """
    Base encoder interface for the encoder-decoder architecture.
    """

    def __init__(self):
        super().__init__()

    def forward(self, X, *args):
        raise NotImplementedError

class Decoder(nn.Module): #@save
    """
    Base decoder interface for the encoder-decoder architecture.
    """

    def __init__(self):
        super().__init__()

    def init_state(self, enc_all_outputs, *args):
        raise NotImplementedError

    def forward(self, X, state):
        raise NotImplementedError

class EncoderDecoder(d2l.Classifier): #@save
    """
    Base class for the encoder-decoder architecture.
    """

    def __init__(self, encoder, decoder):
        super().__init__()

        self.encoder = encoder
        self.decoder = decoder

    def forward(self, enc_X, dec_X, *args):
        enc_all_outputs = self.encoder(enc_X, *args)
        dec_state = self.decoder.init_state(enc_all_outputs, *args)

        # Return decoder output only
        return self.decoder(dec_X, dec_state)[0]