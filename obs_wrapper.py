# obs_wrapper.py
import numpy as np
import gymnasium as gym


class ObsTransform(gym.ObservationWrapper):
    """
    Map [mid, spread, net_sh, rqs, depth, qi, scp_bid, scp_ask, micropressure, macd_hist, bb_dir]
    -> [ret_cents, spread_cents, net_lots, rqs, depth, qi, scp_bid, scp_ask, micropressure, macd_hist, bb_dir],
    with clipping to small ranges so SB3 learns faster.
    """


    def __init__(self, env, clip_ret=5.0, clip_spread=10.0, clip_lots=5.0):
        super().__init__(env)
        # e.g. [ret_cents, spread_c, net_lots, rqs, depth, qi, scp_bid, scp_ask, micropressure, macd_hist, bb_dir]
        low  = np.array([-5,   0,   -5,  -1,   0,  -1,  0,  0,  -1, -10, -1], dtype=np.float32)
        high = np.array([ 5,  10,    5,   1, 1e3,  1,  1,  1,   1,  10,  1], dtype=np.float32)
        self.observation_space = gym.spaces.Box(low=low, high=high, dtype=np.float32)
        self._prev_mid = None
    
    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self._prev_mid = None
        return self.observation(obs), info

    def observation(self, obs):
        mid, spread, net_sh, rqs, depth, qi, scp_bid, scp_ask, micropressure, macd_hist, bb_dir = obs

        # old stuff
        if self._prev_mid is None:
            ret_cents = 0.0
        else:
            ret_cents = (mid - self._prev_mid) * 100.0
        spread_c = spread * 100.0
        net_lots = net_sh / 100.0

        if mid > 0:
            self._prev_mid = mid

        x = np.array([
            ret_cents,
            spread_c,
            net_lots,
            rqs,
            depth,
            qi,
            scp_bid,
            scp_ask,
            micropressure,
            macd_hist,
            bb_dir,
        ], dtype=np.float32)

        x = np.clip(x, self.observation_space.low, self.observation_space.high)
        return x