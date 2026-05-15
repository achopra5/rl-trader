# RL trading on SHIFT (FE570)

Gymnasium environment that connects to the SHIFT market simulator via the `shift` Python API, plus Stable-Baselines3 training scripts (PPO and DQN).

## Prerequisites

- Python 3.10+ recommended
- SHIFT simulator running and reachable at the host/port in `initiator.cfg`
- The **`shift`** package on your `PYTHONPATH` (course / SHIFT installation; not installed by `requirements.txt`)

```bash
pip install -r requirements.txt
```

## Configuration (environment variables)

Secrets are not stored in the repo. Set these before running training or evaluation:

| Variable | Required | Description |
|----------|----------|-------------|
| `SHIFT_PASSWORD` | **Yes** | Password passed to `Trader.connect()` |
| `SHIFT_USER` | No | Default `test001` |
| `SHIFT_INITIATOR_CFG` | No | Path to FIX initiator config; default `initiator.cfg` (in this directory) |
| `SHIFT_SYMBOL` | No | Default `CS1` |

Example:

```bash
export SHIFT_PASSWORD='your-password'
export SHIFT_USER='test001'
cd /path/to/rl_trader_V2.0
python train_ppo.py
```

## Train

```bash
python train_ppo.py   # writes tb_ppo/, ckpt_ppo/, models/ppo_shift.zip
python train_dqn.py   # writes tb_dqn/, ckpt_dqn/, models/dqn_shift.zip
```

TensorBoard: `tensorboard --logdir tb_ppo` or `--logdir tb_dqn`.

## Evaluate a saved model

```bash
python eval_model.py --algo PPO
python eval_model.py --algo DQN --path ckpt_dqn/
```

`--path` may be a `.zip` file or a directory of checkpoints (latest zip is used).

## Optional: `start_sim.sh`

[`start_sim.sh`](start_sim.sh) is **for the SHIFT lab server only**: it uses hard-coded paths under `/home/shiftpub/`. It is not expected to run on a laptop without edits. Use your own process to start the simulator if you are not on that machine.

## Layout

- `rl_trader.py` — `ShiftEnv` (observations, reward, FIX actions)
- `make_shift_env.py` — wrappers + Monitor for SB3
- `obs_wrapper.py` — observation scaling/clipping
- `train_ppo.py` / `train_dqn.py` — training entry points
- `eval_model.py` — single-episode evaluation
- `initiator.cfg`, `FIX*.xml` — FIX session settings (localhost by default)
