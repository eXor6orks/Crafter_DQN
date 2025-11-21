import argparse
import pickle
from pathlib import Path
import random
from collections import deque
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.optim as O

import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

import itertools
from src.crafter_wrapper import Env

class TrainingPlotter:
    def __init__(self):
        plt.ion()
        self.fig = plt.figure(figsize=(12, 8))
        gs = GridSpec(2, 2, figure=self.fig)
        
        self.ax1 = self.fig.add_subplot(gs[0, 0])
        self.ax1.set_title('Loss & TD Error')
        self.ax1.set_xlabel('Steps')
        self.ax1.set_ylabel('Value')
        
        self.ax2 = self.fig.add_subplot(gs[0, 1])
        self.ax2.set_title('Q-values Statistics')
        self.ax2.set_xlabel('Steps')
        self.ax2.set_ylabel('Q-value')
        
        self.ax3 = self.fig.add_subplot(gs[1, :])
        self.ax3.set_title('Epsilon Decay')
        self.ax3.set_xlabel('Steps')
        self.ax3.set_ylabel('Epsilon')
        
        self.steps = []
        self.losses = []
        self.td_errors = []
        self.q_means = []
        self.q_mins = []
        self.q_maxs = []
        self.epsilons = []
        
        plt.tight_layout()
        self.last_update = 0
        
    def update(self, step, loss, td_error, q_mean, q_min, q_max, epsilon):
        self.steps.append(step)
        self.losses.append(loss)
        self.td_errors.append(td_error)
        self.q_means.append(q_mean)
        self.q_mins.append(q_min)
        self.q_maxs.append(q_max)
        self.epsilons.append(epsilon)
        
        if step - self.last_update >= 100:
            self.ax1.clear()
            self.ax2.clear()
            self.ax3.clear()
            
            self.ax1.plot(self.steps, self.losses, label='Loss')
            self.ax1.plot(self.steps, self.td_errors, label='TD Error')
            self.ax1.set_title('Loss & TD Error')
            self.ax1.set_xlabel('Steps')
            self.ax1.set_ylabel('Value')
            self.ax1.legend()
            self.ax1.grid(True)
            
            self.ax2.plot(self.steps, self.q_means, label='Mean Q', color='green')
            self.ax2.fill_between(self.steps, self.q_mins, self.q_maxs, alpha=0.2, color='green')
            self.ax2.set_title('Q-values Statistics')
            self.ax2.set_xlabel('Steps')
            self.ax2.set_ylabel('Q-value')
            self.ax2.legend()
            self.ax2.grid(True)
            
            self.ax3.plot(self.steps, self.epsilons, label='Epsilon', color='red')
            self.ax3.set_title('Epsilon Decay')
            self.ax3.set_xlabel('Steps')
            self.ax3.set_ylabel('Epsilon')
            self.ax3.legend()
            self.ax3.grid(True)
            
            plt.tight_layout()
            plt.pause(0.01)
            self.last_update = step
            
    def save(self, path):
        plt.savefig(path)


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def _save_stats(episodic_returns, crt_step, path):
    episodic_returns = torch.tensor(episodic_returns)
    avg_return = episodic_returns.mean().item()
    print(
        "[{:06d}] eval results: R/ep={:03.2f}, std={:03.2f}.".format(
            crt_step, avg_return, episodic_returns.std().item()
        )
    )
    with open(path + "/eval_stats.pkl", "ab") as f:
        pickle.dump({"step": crt_step, "avg_return": avg_return}, f)


def eval(agent, env, crt_step, opt):
    episodic_returns = []
    for _ in range(opt.eval_episodes):
        obs, done = env.reset(), False
        episodic_returns.append(0)
        while not done:
            action = agent.act(obs)
            obs, reward, done, info = env.step(action)
            episodic_returns[-1] += reward

    _save_stats(episodic_returns, crt_step, opt.logdir)


def _info(opt):
    try:
        int(opt.logdir.split("/")[-1])
    except:
        print(
            "Warning, logdir path should end in a number indicating a separate"
            + "training run, else the results might be overwritten."
        )
    if Path(opt.logdir).exists():
        print("Warning! Logdir path exists, results can be corrupted.")
    print(f"Saving results in {opt.logdir}.")
    print(
        f"Observations are of dims ({opt.history_length},84,84),"
        + "with values between 0 and 1."
    )

def get_epsilon_schedule(start=1.0, end=0.1, steps=500):
    eps_step = (start - end) / steps
    def frange(start, end, step):
        x = start
        while x > end:
            yield x
            x -= step
    return itertools.chain(frange(start, end, eps_step), itertools.repeat(end))

def train(agent, env, eval_env, opt, step_num=100_000, eval_interval=10_000, logdir="logdir"):
    stats = {"step_idx": [], "ep_rewards": [], "ep_steps": []}
    state = env.reset()

    done = False
    ep_r, ep_steps, ep_idx = 0, 0, 0

    recent_rewards = deque(maxlen=100)

    for step in range(step_num):
        if state.ndim == 3:
            state_t = state.unsqueeze(0).to(DEVICE)
        else:
            state_t = state.to(DEVICE)

        action = agent.step(state_t)
        next_state, reward, done, _ = env.step(action)

        agent.learn(state, action, float(reward), next_state, done)
        # print(f"state : {state},\n action : {action},\n reward : {float(reward)}, \n next step : {next_state}, \n done : {done}")
        ep_r += reward
        ep_steps += 1
        state = next_state

        if done:
            recent_rewards.append(ep_r)
            stats["step_idx"].append(step)
            stats["ep_rewards"].append(ep_r)
            stats["ep_steps"].append(ep_steps)

            # if len(recent_rewards) >= 10:
            #     print(f"Step {step}: Avg reward over last 10 episodes: {np.mean(recent_rewards):.2f}")

            state = env.reset()
            ep_r, ep_steps = 0, 0
            ep_idx += 1

            # if ep_idx % 10 == 0:
            #     print(f"[Ep {ep_idx:03d}] Step {step:06d} | R/ep={np.mean(stats['ep_rewards'][-10:]):.2f}")

        if step % eval_interval == 0 and step > 0:
            eval_agent(agent, eval_env, episodes=5, step_idx=step, logdir=logdir)

    print("=== Training done ===")
    eval_agent(agent, eval_env, episodes=50, step_idx=step_num, logdir=logdir)
    return stats

class ReplayMemory:
    def __init__(self, size=1000, batch_size=32):
        self._buffer = deque(maxlen=size)
        self._batch_size = batch_size
    
    def push(self, transition):
        self._buffer.append(transition)
    
    def sample(self):
        s, a, r, s_, d = zip(*random.sample(self._buffer, self._batch_size))

        states = torch.stack(s).to(DEVICE)
        actions = torch.tensor(a, dtype=torch.int64).unsqueeze(1).to(DEVICE)
        rewards = torch.tensor(r, dtype=torch.float32).unsqueeze(1).to(DEVICE)
        next_states = torch.stack(s_).to(DEVICE)
        done = torch.tensor(d, dtype=torch.uint8).unsqueeze(1).to(DEVICE)

        return states, actions, rewards, next_states, done
    
    def __len__(self):
        return len(self._buffer)


def get_estimator(action_num, input_ch=4, lin_size=128):
    return nn.Sequential(
        nn.Conv2d(input_ch, 32, kernel_size=8, stride=4),
        nn.ReLU(inplace=True),
        nn.Conv2d(32, 64, kernel_size=4, stride=2),
        nn.ReLU(inplace=True),
        nn.Conv2d(64, 64, kernel_size=3, stride=1),
        nn.ReLU(inplace=True),
        nn.Flatten(),
        nn.Linear(64 * 7 * 7, lin_size),
        nn.ReLU(inplace=True),
        nn.Linear(lin_size, action_num),
    ).to(DEVICE)

class DQN:
    def __init__(
        self,
        estimator,
        buffer,
        optimizer,
        action_num,
        gamma=0.97,
        update_steps=4,
        update_target_steps=1000,
        warmup_steps=1000,
        eps_start=1.0,
        eps_end=0.01,
        eps_decay_steps=300_000,
    ):
        self._estimator = estimator
        self._target_estimator = deepcopy(estimator)
        self._buffer = buffer
        self._optimizer = optimizer
        self._action_num = action_num
        self._gamma = gamma
        self._update_steps = update_steps
        self._update_target_steps = update_target_steps
        self._warmup_steps = warmup_steps
        self._step_cnt = 0
        # epsilon schedule params (linear decay)
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_steps = eps_decay_steps
        # Initialize plotter
        self.plotter = TrainingPlotter()
        assert warmup_steps > self._buffer._batch_size, (
            "You should have at least a batch in the ER.")
    
    def step(self, state):
        # ensure correct input shape
        if self._step_cnt < self._warmup_steps:
            # print("Exploir")
            return torch.randint(self._action_num, (1,)).item()
        
        eps = self._current_epsilon()
        if torch.rand(1).item() < eps:
            return torch.randint(self._action_num, (1,)).item()
        # greedy: compute q-values and return python int action
        with torch.no_grad():
            qvals = self._estimator(state)
            # support both (action_dim,) and (1,action_dim)
            if qvals.dim() == 1:
                return int(qvals.argmax().item())
            elif qvals.dim() == 2:
                return int(qvals.argmax(dim=1).item())
            else:
                return int(qvals.view(-1).argmax().item())


    def learn(self, state, action, reward, state_, done):

        # add transition to the experience replay
        self._buffer.push((state, action, reward, state_, done))

        if self._step_cnt < self._warmup_steps:
            self._step_cnt += 1
            return

        if self._step_cnt % self._update_steps == 0:
            # sample from experience replay and do an update
            batch = self._buffer.sample() 
            self._update(*batch)
        
        # update the target estimator
        if self._step_cnt % self._update_target_steps == 0:
            self._target_estimator.load_state_dict(self._estimator.state_dict())

        self._step_cnt += 1

    def _current_epsilon(self):
        # linear decay starting after warmup_steps
        if self._step_cnt <= self._warmup_steps:
            return self.eps_start
        steps_since = max(0, self._step_cnt - self._warmup_steps)
        frac = min(1.0, steps_since / float(self.eps_decay_steps)) if self.eps_decay_steps > 0 else 1.0
        return float(self.eps_start + frac * (self.eps_end - self.eps_start))

    def _update(self, states, actions, rewards, states_, done):
        q_values = self._estimator(states)
        with torch.no_grad():
            q_values_ = self._target_estimator(states_)
        
        qsa = q_values.gather(1, actions)
        qsa_ = q_values_.max(1, keepdim=True)[0]

        target_qsa = rewards + self._gamma * qsa_ * (1 - done.float())

        loss = (qsa - target_qsa).pow(2).mean()

        self._optimizer.zero_grad() 
        loss.backward()
        self._optimizer.step()

        # Update plots every step
        td_error = (target_qsa - qsa).abs().mean().item()
        self.plotter.update(
            step=self._step_cnt,
            loss=loss.item(),
            td_error=td_error,
            q_mean=q_values.mean().item(),
            q_min=q_values.min().item(),
            q_max=q_values.max().item(),
            epsilon=self._current_epsilon()
        )

        # Print stats every 1000 steps
        if self._step_cnt % 1000 == 0:
            print(
                f"[Step {self._step_cnt:06d}] "
                f"Loss={loss.item():.3f}, "
                f"TD-error={td_error:.3f}, "
                f"Q-values: avg={q_values.mean().item():.3f}, "
                f"Eps={self._current_epsilon():.3f}"
            )
            
    def save(self, path):
        """Sauvegarde l'état du modèle"""
        torch.save({
            'estimator_state_dict': self._estimator.state_dict(),
            'target_estimator_state_dict': self._target_estimator.state_dict(),
            'optimizer_state_dict': self._optimizer.state_dict(),
            'step_cnt': self._step_cnt
        }, path)

    def load(self, path):
        """Recharge l'état du modèle"""
        checkpoint = torch.load(path)
        self._estimator.load_state_dict(checkpoint['estimator_state_dict'])
        self._target_estimator.load_state_dict(checkpoint['target_estimator_state_dict']) 
        self._optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self._step_cnt = checkpoint['step_cnt']

class DDQN:
    """Double DQN implementation.

    Same external API as `DQN` (step, learn, save, load) but computes targets
    using Double DQN: action is selected by the online network (argmax on
    estimator) and its value is read from the target network.
    """
    def __init__(
        self,
        estimator,
        buffer,
        optimizer,
        action_num,
        gamma=0.97,
        update_steps=4,
        update_target_steps=1000,
        warmup_steps=1000,
        eps_start=1.0,
        eps_end=0.01,
        eps_decay_steps=300_000,
    ):
        self._estimator = estimator
        self._target_estimator = deepcopy(estimator)
        self._buffer = buffer
        self._optimizer = optimizer
        self._action_num = action_num
        self._gamma = gamma
        self._update_steps = update_steps
        self._update_target_steps = update_target_steps
        self._warmup_steps = warmup_steps
        self._step_cnt = 0
        # epsilon schedule params (linear decay)
        self.eps_start = eps_start
        self.eps_end = eps_end
        self.eps_decay_steps = eps_decay_steps
        self.plotter = TrainingPlotter()
        assert warmup_steps > self._buffer._batch_size, (
            "You should have at least a batch in the ER.")

    def step(self, state):
        if self._step_cnt < self._warmup_steps:
            return torch.randint(self._action_num, (1,)).item()

        eps = self._current_epsilon()
        if torch.rand(1).item() < eps:
            return torch.randint(self._action_num, (1,)).item()

        with torch.no_grad():
            qvals = self._estimator(state)
            if qvals.dim() == 1:
                return int(qvals.argmax().item())
            elif qvals.dim() == 2:
                return int(qvals.argmax(dim=1).item())
            else:
                return int(qvals.view(-1).argmax().item())

    def learn(self, state, action, reward, state_, done):
        # push transition
        self._buffer.push((state, action, reward, state_, done))

        if self._step_cnt < self._warmup_steps:
            self._step_cnt += 1
            return

        if self._step_cnt % self._update_steps == 0:
            batch = self._buffer.sample()
            self._update(*batch)

        if self._step_cnt % self._update_target_steps == 0:
            self._target_estimator.load_state_dict(self._estimator.state_dict())

        self._step_cnt += 1

    def _update(self, states, actions, rewards, states_, done):
        q_values = self._estimator(states)

        # Double DQN target calculation
        with torch.no_grad():
            # actions chosen by online network
            next_actions = self._estimator(states_).argmax(dim=1, keepdim=True)
            # values read from target network
            q_values_target_next = self._target_estimator(states_)
            qsa_ = q_values_target_next.gather(1, next_actions)

        qsa = q_values.gather(1, actions)
        target_qsa = rewards + self._gamma * qsa_ * (1 - done.float())

        loss = (qsa - target_qsa).pow(2).mean()

        self._optimizer.zero_grad()
        loss.backward()
        self._optimizer.step()

        # Update plots every step
        td_error = (target_qsa - qsa).abs().mean().item()
        self.plotter.update(
            step=self._step_cnt,
            loss=loss.item(),
            td_error=td_error,
            q_mean=q_values.mean().item(),
            q_min=q_values.min().item(),
            q_max=q_values.max().item(),
            epsilon=self._current_epsilon()
        )

        # Print stats every 1000 steps
        if self._step_cnt % 1000 == 0:
            print(
                f"[Step {self._step_cnt:06d}] "
                f"Loss={loss.item():.3f}, "
                f"TD-error={td_error:.3f}, "
                f"Q-values: avg={q_values.mean().item():.3f}, "
                f"Eps={self._current_epsilon():.3f}"
            )

    def save(self, path):
        torch.save({
            'estimator_state_dict': self._estimator.state_dict(),
            'target_estimator_state_dict': self._target_estimator.state_dict(),
            'optimizer_state_dict': self._optimizer.state_dict(),
            'step_cnt': self._step_cnt
        }, path)

    def load(self, path):
        checkpoint = torch.load(path)
        self._estimator.load_state_dict(checkpoint['estimator_state_dict'])
        self._target_estimator.load_state_dict(checkpoint['target_estimator_state_dict'])
        self._optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self._step_cnt = checkpoint['step_cnt']

    def _current_epsilon(self):
        # linear decay starting after warmup_steps
        if self._step_cnt <= self._warmup_steps:
            return self.eps_start
        steps_since = max(0, self._step_cnt - self._warmup_steps)
        frac = min(1.0, steps_since / float(self.eps_decay_steps)) if self.eps_decay_steps > 0 else 1.0
        return float(self.eps_start + frac * (self.eps_end - self.eps_start))

# ============================================================
# ===============   EVALUATION   =============================
# ============================================================
def eval_agent(agent, env, episodes=5, step_idx=0, logdir="logdir"):
    # deterministic eval: model in eval mode, no grad
    agent._estimator.eval()
    # Note: we call estimator directly (greedy) so no need to modify agent epsilon

    rewards = []
    for ep in range(episodes):
        # optional: fix per-episode seed to reduce variance / make reproducible
        seed = 1000 + step_idx + ep
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)

        obs = env.reset()
        done = False
        ep_r = 0.0
        while not done:
            # greedy action directly from estimator (no epsilon, no side-effects)
            with torch.no_grad():
                s = obs.unsqueeze(0).to(DEVICE) if obs.ndim == 3 else obs.to(DEVICE).unsqueeze(0)
                qvals = agent._estimator(s)
                action = int(qvals.argmax(dim=1).item())
            obs, reward, done, _ = env.step(action)
            ep_r += reward
        rewards.append(ep_r)

    # restore
    agent._estimator.train()

    avg_r = np.mean(rewards)
    std_r = np.std(rewards)
    max_r = np.max(rewards)
    min_r = np.min(rewards)

    print(f"[Eval step {step_idx}] R/ep={avg_r:.2f} ± {std_r:.2f} (min={min_r:.1f}, max={max_r:.1f})")

    Path(logdir).mkdir(parents=True, exist_ok=True)
    with open(Path(logdir) / "eval_stats.pkl", "ab") as f:
        pickle.dump({"step": step_idx, "avg_return": avg_r}, f)

    return avg_r

def main(opt):
    _info(opt)
    opt.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # opt.device = torch.device("cpu")
    env = Env("train", opt)
    eval_env = Env("eval", opt)
    net = get_estimator(env.action_space.n, input_ch=opt.history_length)
    if getattr(opt, 'double_dqn', False):
        print("Double DQN")
        agent = DDQN(
                    net,
                    ReplayMemory(size=100000, batch_size=64),
                    O.Adam(net.parameters(), lr=1e-4),
                    env.action_space.n,
                    warmup_steps=10000,
                    update_steps=4,
                    update_target_steps=1000,
                    eps_start=opt.eps_start,
                    eps_end=opt.eps_end,
                    eps_decay_steps=opt.eps_decay_steps,
                )
    else:
        agent = DQN(
                    net,
                    ReplayMemory(size=100000, batch_size=64),
                    O.Adam(net.parameters(), lr=1e-4),
                    env.action_space.n,
                    warmup_steps=10000,
                    update_steps=4,
                    update_target_steps=1000,
                    eps_start=opt.eps_start,
                    eps_end=opt.eps_end,
                    eps_decay_steps=opt.eps_decay_steps,
                )
    stats = train(
        agent,
        env,
        eval_env,
        opt,
        step_num=opt.steps,
        eval_interval=opt.eval_interval, 
        logdir=opt.logdir
    )

    # Save training plots
    agent.plotter.save(f"{opt.logdir}/training_plots.png")
    
    # Save model checkpoint
    agent.save(f"{opt.logdir}/model_checkpoint.pth")


def get_options():
    """ Configures a parser. Extend this with all the best performing hyperparameters of
        your agent as defaults.

        For devel purposes feel free to change the number of training steps and
        the evaluation interval.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument("--logdir", default="logdir/random_agent/0")
    parser.add_argument(
        "--steps",
        type=int,
        metavar="STEPS",
        default=1_000_000,
        help="Total number of training steps.",
    )
    parser.add_argument(
        "-hist-len",
        "--history-length",
        default=4,
        type=int,
        help="The number of frames to stack when creating an observation.",
    )
    parser.add_argument(
        "--eval-interval",
        type=int,
        default=100_000,
        metavar="STEPS",
        help="Number of training steps between evaluations",
    )
    parser.add_argument(
        "--eval-episodes",
        type=int,
        default=50,
        metavar="N",
        help="Number of evaluation episodes to average over",
    )
    parser.add_argument(
        "--double-dqn",
        action="store_true",
        help="Use Double DQN agent implementation (DDQN class)",
    )
    parser.add_argument(
        "--eps-start",
        type=float,
        default=1.0,
        help="Epsilon start value for epsilon-greedy",
    )
    parser.add_argument(
        "--eps-end",
        type=float,
        default=0.01,
        help="Epsilon final value for epsilon-greedy",
    )
    parser.add_argument(
        "--eps-decay-steps",
        type=int,
        default=200000,
        help="Number of steps over which to linearly decay epsilon",
    )
    return parser.parse_args()

if __name__ == "__main__":
    main(get_options())
