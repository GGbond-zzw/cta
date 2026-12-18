"""The ten report sleeves, in frozen portfolio order."""
from . import historical_skewness_252d
from . import xsmom_252_21
from . import smoothed_close_carry
from . import volume_burst_vol_reversal_60d
from . import cta_relative_carry
from . import cta_vol_scaled_carry
from . import cta_acceleration

from . import acc_price, acc_vol, liquidation_conflict_factor
PACKAGES = (
    historical_skewness_252d,
    xsmom_252_21,
    smoothed_close_carry,
    volume_burst_vol_reversal_60d,
    cta_relative_carry,
    cta_vol_scaled_carry,
    cta_acceleration, acc_price, acc_vol, liquidation_conflict_factor,
)
BUILDERS = {module.FACTOR_NAME: module.build for module in PACKAGES}
PARAMETERS = {module.FACTOR_NAME: module.PARAMETERS for module in PACKAGES}
