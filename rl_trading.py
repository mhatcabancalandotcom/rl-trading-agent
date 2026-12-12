"""RL trading experiment matching the Hander Quant script.
Usage: python rl_trading.py train SEED   |   python rl_trading.py evaluate
"""
import sys, json, os
import numpy as np, pandas as pd
import gymnasium as gym
from gymnasium import spaces

HERE = os.path.dirname(os.path.abspath(__file__))
WINDOW, VOLWIN, NORMWIN = 30, 20, 252
COST_TRAIN = 0.0005      # 5 bps per unit of position change
LAMBDA_DD = 0.5          # drawdown penalty weight
EP_LEN = 252             # training episodes: one trading year from a random start
TIMESTEPS = 300_000
SEEDS = [1, 2, 3, 4, 5]
SPLITS = {"train": ("2005-01-01", "2018-12-31"),
          "val":   ("2019-01-01", "2020-12-31"),
          "test":  ("2021-01-01", "2025-12-31")}
POS = np.array([0.0, 1.0, -1.0])   # 0 = cash, 1 = long, 2 = short


def load_features():
    df = pd.read_csv(os.path.join(HERE, "spy.csv"), parse_dates=["Date"], index_col="Date")
    px = df["Close"].astype(float)
    ret = np.log(px).diff()
    # rolling z-score using ONLY past data (shift(1) so day t's stats exclude day t)
    mu = ret.rolling(NORMWIN).mean().shift(1)
    sd = ret.rolling(NORMWIN).std().shift(1)
    z = ((ret - mu) / sd).clip(-5, 5)
    vol = ret.rolling(VOLWIN).std() * np.sqrt(252)
    vz = ((vol - vol.rolling(NORMWIN).mean().shift(1)) / vol.rolling(NORMWIN).std().shift(1)).clip(-5, 5)
    out = pd.DataFrame({"ret": ret, "z": z, "vol": vol, "volz": vz}).dropna()
    return out


def split(df, name):
    a, b = SPLITS[name]
    return df.loc[a:b]


class TradingEnv(gym.Env):
    """Decide at close of day t using data up to t; position earns return of t+1."""
    def __init__(self, df, cost=COST_TRAIN, lam=LAMBDA_DD, episode_len=EP_LEN, random_start=True, can_terminate=True):
        super().__init__()
        self.ret = df["ret"].values.astype(np.float64)
        self.z = df["z"].values.astype(np.float32)
        self.volz = df["volz"].values.astype(np.float32)
        self.cost, self.lam = cost, lam
        self.episode_len, self.random_start = episode_len, random_start
        self.can_terminate = can_terminate
        self.action_space = spaces.Discrete(3)
        self.observation_space = spaces.Box(-np.inf, np.inf, shape=(WINDOW + 2,), dtype=np.float32)

    def _obs(self):
        t = self.t
        return np.concatenate([self.z[t - WINDOW + 1:t + 1], [self.volz[t], self.pos]]).astype(np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        last_start = len(self.ret) - 2 - (self.episode_len or 0)
        if self.random_start and self.episode_len:
            self.t = int(self.np_random.integers(WINDOW - 1, last_start))
        else:
            self.t = WINDOW - 1
        self.start, self.pos, self.value, self.peak, self.dd = self.t, 0.0, 1.0, 1.0, 0.0
        return self._obs(), {}

    def step(self, action):
        new_pos = POS[int(action)]
        trade = abs(new_pos - self.pos)
        r_next = self.ret[self.t + 1]                     # revealed AFTER the decision
        pnl = new_pos * r_next - self.cost * trade        # log-return approx of PnL net of cost
        self.value *= np.exp(pnl)
        self.peak = max(self.peak, self.value)
        dd = 1.0 - self.value / self.peak
        reward = pnl - self.lam * max(0.0, dd - self.dd)
        self.dd, self.pos = dd, new_pos
        self.t += 1
        terminated = self.can_terminate and self.value < 0.5                     # account lost half: episode over
        truncated = (self.t >= len(self.ret) - 1) or (
            self.episode_len is not None and self.t - self.start >= self.episode_len)
        return self._obs(), float(reward), bool(terminated), bool(truncated), {"pos": new_pos}


def run_policy(df, model, vecnorm):
    """Deterministic pass over the whole period; returns daily position series (decided at t, held t->t+1)."""
    env = TradingEnv(df, episode_len=None, random_start=False, can_terminate=False)
    obs, _ = env.reset()
    positions = []
    done = False
    while not done:
        o = vecnorm.normalize_obs(obs[None]) if vecnorm is not None else obs[None]
        a, _ = model.predict(o, deterministic=True)
        obs, _, term, trunc, info = env.step(int(a[0]))
        positions.append(info["pos"])
        done = term or trunc
    # position decided at index t applies to return at t+1
    idx = df.index[WINDOW:WINDOW + len(positions)]
    return pd.Series(positions, index=idx)


def backtest(pos, ret, cost):
    """pos[t] is held over day t (already shifted). cost per unit of position change."""
    ret = ret.loc[pos.index]
    trades = pos.diff().abs().fillna(pos.abs())
    daily = pos * ret - cost * trades
    eq = np.exp(daily.cumsum())
    return daily, eq, trades


def metrics(daily, eq, trades):
    years = len(daily) / 252
    cagr = eq.iloc[-1] ** (1 / years) - 1
    simple = np.exp(daily) - 1
    sharpe = np.sqrt(252) * simple.mean() / simple.std() if simple.std() > 0 else 0.0
    mdd = (1 - eq / eq.cummax()).max()
    return {"CAGR": cagr, "Sharpe": sharpe, "MaxDD": mdd,
            "Turnover": trades.sum() / years, "Final": eq.iloc[-1],
            "TimeLong": float((daily.index.size and 0) or 0)}


def baselines(df):
    """Return dict name -> position series aligned to df returns (held over day t)."""
    ret = df["ret"]
    px = np.exp(ret.cumsum())
    bh = pd.Series(1.0, index=df.index)
    ma = (px.rolling(50).mean() > px.rolling(200).mean()).astype(float).shift(1)   # decide t-1, hold t
    vt = (0.15 / df["vol"]).clip(upper=1.0).shift(1)
    return {"Buy & Hold": bh, "MA 50/200": ma, "Vol targeting 15%": vt}


# ---------------------------------------------------------------- training
def train(seed):
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    from stable_baselines3.common.callbacks import BaseCallback
    from stable_baselines3.common.monitor import Monitor
    import torch
    torch.set_num_threads(1)
    feats = load_features()
    tr, va = split(feats, "train"), split(feats, "val")
    env = VecNormalize(DummyVecEnv([lambda: Monitor(TradingEnv(tr))]), norm_obs=True, norm_reward=True)
    env.seed(seed)
    log = []

    class EvalCB(BaseCallback):
        def _on_step(self):
            if self.num_timesteps % 10_000 == 0:
                rec = {"t": self.num_timesteps}
                for name, d in (("train", tr), ("val", va)):
                    p = run_policy(d, self.model, env)
                    daily, eq, trades = backtest(p, d["ret"], COST_TRAIN)
                    rec[name + "_logret_pa"] = float(daily.mean() * 252)
                    rec[name + "_turnover"] = float(trades.sum() / (len(daily) / 252))
                ep = [e["r"] for e in self.model.ep_info_buffer]
                rec["ep_rew_mean"] = float(np.mean(ep)) if ep else None
                log.append(rec)
                print(json.dumps(rec), flush=True)
            return True

    model = PPO("MlpPolicy", env, learning_rate=3e-4, n_steps=2048, batch_size=64, gamma=0.99,
                ent_coef=0.01, seed=seed, verbose=0, device="cpu")
    model.learn(total_timesteps=TIMESTEPS, callback=EvalCB())
    out = os.path.join(HERE, "runs")
    os.makedirs(out, exist_ok=True)
    model.save(f"{out}/ppo_seed{seed}")
    env.save(f"{out}/vecnorm_seed{seed}.pkl")
    json.dump(log, open(f"{out}/curve_seed{seed}.json", "w"))


# ---------------------------------------------------------------- evaluation
def evaluate():
    from stable_baselines3 import PPO
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    feats = load_features()
    out = os.path.join(HERE, "runs")
    costs = {"no costs": 0.0, "5 bps": 0.0005, "10 bps + 5 bps slippage": 0.0015}
    rows, positions = [], {}
    for seed in SEEDS:
        model = PPO.load(f"{out}/ppo_seed{seed}", device="cpu")
        for period in ("train", "val", "test"):
            d = split(feats, period)
            vn = VecNormalize.load(f"{out}/vecnorm_seed{seed}.pkl", DummyVecEnv([lambda: TradingEnv(d)]))
            vn.training, vn.norm_reward = False, False
            p = run_policy(d, model, vn)
            positions[(seed, period)] = p
            for cname, c in costs.items():
                m = metrics(*backtest(p, d["ret"], c))
                m.update(strategy=f"PPO seed {seed}", period=period, costs=cname,
                         pct_long=float((p > 0).mean()), pct_short=float((p < 0).mean()),
                         pct_cash=float((p == 0).mean()))
                rows.append(m)
    for period in ("train", "val", "test"):
        d = split(feats, period)
        ref_idx = positions[(SEEDS[0], period)].index
        for name, p in baselines(feats).items():
            p = p.loc[ref_idx].fillna(0.0)
            for cname, c in costs.items():
                m = metrics(*backtest(p, d["ret"], c))
                m.update(strategy=name, period=period, costs=cname,
                         pct_long=float((p > 0).mean()), pct_short=0.0, pct_cash=float((p == 0).mean()))
                rows.append(m)
    res = pd.DataFrame(rows).drop(columns=["TimeLong"])
    res.to_csv(os.path.join(out, "results.csv"), index=False)
    pd.to_pickle(positions, os.path.join(out, "positions.pkl"))
    print(res.to_string())


if __name__ == "__main__":
    if sys.argv[1] == "train":
        train(int(sys.argv[2]))
    else:
        evaluate()
