# tb_heartbeat.py
from stable_baselines3.common.callbacks import BaseCallback

class TBHeartbeat(BaseCallback):
    """
    Logs a few simple scalars regularly so TensorBoard shows data
    even before learning_starts is reached.
    """
    def __init__(self, every_n_steps=50, verbose=0):
        super().__init__(verbose)
        self.every_n_steps = every_n_steps

    def _on_step(self) -> bool:
        if self.num_timesteps % self.every_n_steps == 0:
            self.logger.record("debug/num_timesteps", float(self.num_timesteps))
            te = self.training_env
            if hasattr(te, "get_attr"):
                try:
                    traders = te.get_attr("t")
                    symbols = te.get_attr("symbol")
                    if (
                        traders
                        and symbols
                        and traders[0] is not None
                        and symbols[0]
                    ):
                        net_sh = float(
                            traders[0]
                            .get_portfolio_item(symbols[0])
                            .get_shares()
                        )
                        self.logger.record("debug/net_shares", net_sh)
                except Exception:
                    pass
        return True
