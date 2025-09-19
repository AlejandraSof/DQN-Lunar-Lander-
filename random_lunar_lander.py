import gym
from dqn import Agent
from utils import plot_learning_curve
import numpy as np

if __name__ == '__main__':
    env = gym.make('LunarLander-v2', render_mode="human")
    agent = Agent(gamma=0.99, epsilon=1.0, batch_size=64, n_actions=4, eps_end=0.01,
                  input_dims=[8], lr=0.001)
    scores, eps_history = [], []
    n_games = 20

    for i in range(n_games):
        score = 0
        done = False
        observation = env.reset()[0]
        while not done:
            env.render()
            action = env.action_space.sample()
            observation_, reward, done, _, info = env.step(action)
            score += reward
            observation = observation_
        scores.append(score)
        eps_history.append(agent.epsilon)

        avg_score = np.mean(scores[:])

        print('episode ', i, 'score %.2f' % score,
              'average score %.2f' % avg_score,
              'epsilon %.2f' % agent.epsilon)
    x = [i + 1 for i in range(n_games)]
    filename = 'lunar_lander_random.png'
    plot_learning_curve(x, scores, eps_history, filename)