import gym
from dqn import Agent
from utils import plot_learning_curve
import numpy as np

if __name__ == '__main__':
    env = gym.make('LunarLander-v2', render_mode="human")
    agent = Agent(gamma=0.99, epsilon=1.0, batch_size=64, n_actions=4, eps_end=0.01,
                  input_dims=[8], lr=0.001)
    scores, eps_history = [], []
    n_games = 500

    for i in range(n_games):
        score = 0
        done = False
        observation = env.reset()[0]
        while not done:
            env.render()
            # You should select an action based on agent's observation.
            # Tip: use the function choose_action from agent class in dqn.py
            action = agent.choose_action(observation)
            # observation_ = new observation from the environment after an action is taken.
            observation_, reward, done, _, info = env.step(action)
            score += reward
            # Store information on replay memory so that we can perform the dqn learning strategy.
            # Tip: use functions store_transition learn() from agent class in dqn.py.
            # Two lines of code are enough.
            agent.store_transition(observation, action, reward, observation_, done)
            agent.learn()
            observation = observation_
        scores.append(score)
        eps_history.append(agent.epsilon)

        avg_score = np.mean(scores[:])

        print('episode ', i, 'score %.2f' % score,
              'average score %.2f' % avg_score,
              'epsilon %.2f' % agent.epsilon)
    x = [i + 1 for i in range(n_games)]
    filename = 'lunar_lander.png'
    plot_learning_curve(x, scores, eps_history, filename)