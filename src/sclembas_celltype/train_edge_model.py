"""
Trainer for `SignalingModelDeltaA`.

The upstream single-cell trainer, `TrainSC`, already does everything the edge model needs:

  * ΔA is a parameter of the signaling network, so it is in `mod.parameters()` and is
    optimized by the same Adam optimizer, learning-rate schedule and gradient noise as A.
  * The training loop calls `signaling_network.sign_regularization`, `.L1_reg`,
    `.get_SS_loss`, `.count_sign_mismatch` and `.implement_mask`; `BioNetSCDeltaA`
    overrides the first four so that they account for ΔA.

Only two small adjustments are needed, both below.
"""

from scLEMBAS.model.bionetwork import BioNetSC
from scLEMBAS.model.train import TrainSC

from .edge_model import BioNetSCDeltaA


class TrainSCDeltaA(TrainSC):
    """Upstream `TrainSC` with (1) a relaxed type check and (2) one extra logging column."""

    def __init__(self, mod, **kwargs):
        """Same arguments as upstream `TrainSC` (pass them by keyword)."""
        if not isinstance(mod.signaling_network, BioNetSCDeltaA):
            raise ValueError('TrainSCDeltaA expects a model built with SignalingModelDeltaA')

        # (1) Upstream `TrainSC.__init__` (train.py:1060 at 32d362b) rejects any network whose
        # class is not exactly `BioNetSC` (`type(...) is BioNetSC`), which also rejects
        # subclasses. Rather than edit the upstream package, the network's class is set to
        # `BioNetSC` only while that constructor runs, then restored. The constructor does not
        # call any method that `BioNetSCDeltaA` overrides (checked against 32d362b), so this
        # changes nothing except letting the check pass.
        real_class = type(mod.signaling_network)
        mod.signaling_network.__class__ = BioNetSC
        try:
            super().__init__(mod=mod, **kwargs)
        finally:
            mod.signaling_network.__class__ = real_class

    def _initialize_tracking(self):
        """(2) Add a logging column for the ΔA sparsity penalty.

        Each training step logs one value per entry of the signaling network's regularization
        dictionary, in order. `BioNetSCDeltaA.L1_reg` appends 'delta_A_L1_loss' after the
        categorical-bias L1 term, so the column goes right after 'sn_param_reg_cat_bias_L1_loss'.
        """
        super()._initialize_tracking()
        position = self._stats_cols.index('sn_param_reg_cat_bias_L1_loss') + 1
        self._stats_cols.insert(position, 'sn_param_reg_delta_A_L1_loss')
