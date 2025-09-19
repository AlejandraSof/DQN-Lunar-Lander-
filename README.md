# 🚀 DQN Lunar Lander - Deep Reinforcement Learning

A **Deep Q-Network (DQN)** implementation that trains an AI agent to successfully land a spacecraft using **reinforcement learning**. This project demonstrates advanced machine learning concepts including neural networks, experience replay, and epsilon-greedy exploration.

![Lunar Lander Demo](lunar_lander.png)

## 🎯 **Project Overview**

This project implements a **Deep Q-Network** to solve OpenAI Gym's `LunarLander-v2` environment. The AI agent learns to control a spacecraft's engines to achieve safe landings between designated flags.

### **🧠 Key Features:**
- **Deep Q-Network (DQN)** with PyTorch implementation
- **Experience Replay** for stable learning
- **Epsilon-Greedy** exploration strategy
- **Custom reward shaping** for optimal landing behavior
- **Real-time visualization** of training progress
- **Performance comparison** with random baseline

### **🎮 Environment Details:**
- **State Space**: 8 dimensions (position, velocity, angle, angular velocity, leg contact)
- **Action Space**: 4 discrete actions (do nothing, fire left/main/right engines)
- **Goal**: Land between flags with minimal fuel consumption
- **Success Criteria**: Achieve average score of 200+ over 100 consecutive episodes

## 🏗️ **Architecture**

### **Neural Network Structure:**
```
Input Layer (8 neurons) → Hidden Layer (256 neurons) → Hidden Layer (256 neurons) → Output Layer (4 neurons)
```

### **DQN Components:**
1. **Deep Q-Network**: Multi-layer perceptron with ReLU activations
2. **Experience Replay Buffer**: Stores transitions for batch learning
3. **Epsilon-Greedy Policy**: Balances exploration vs exploitation
4. **Reward Function**: Encourages stable landing with minimal fuel usage

## 🚀 **Quick Start**

### **Prerequisites:**
```bash
Python 3.8+
pip (or conda)
```

### **Installation:**
```bash
# Clone the repository
git clone https://github.com/AlejandraSof/DQN-Lunar-Lander-.git
cd DQN-Lunar-Lander-

# Install dependencies
pip install -r requirements.txt

# Alternative: Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### **Training the Agent:**
```bash
# Train DQN agent (default: 500 episodes)
python main.py

# Compare with random baseline
python random_lunar_lander.py
```

## 📊 **Usage Examples**

### **1. Basic Training:**
```python
from dqn import Agent
import gym

env = gym.make('LunarLander-v2', render_mode="human")
agent = Agent(gamma=0.99, epsilon=1.0, batch_size=64, n_actions=4, 
              eps_end=0.01, input_dims=[8], lr=0.001)

# Training loop
for episode in range(500):
    observation = env.reset()[0]
    score = 0
    
    while not done:
        action = agent.choose_action(observation)
        observation_, reward, done, _, info = env.step(action)
        agent.store_transition(observation, action, reward, observation_, done)
        agent.learn()
        score += reward
        observation = observation_
```

### **2. Custom Parameters:**
```python
# Advanced agent configuration
agent = Agent(
    gamma=0.995,        # Discount factor
    epsilon=1.0,        # Initial exploration rate
    eps_end=0.005,      # Final exploration rate
    eps_dec=1e-4,       # Exploration decay rate
    lr=0.0005,          # Learning rate
    batch_size=128,     # Training batch size
    max_mem_size=200000 # Replay buffer size
)
```

## 📈 **Algorithm Details**

### **Deep Q-Learning Process:**
1. **Observation**: Agent receives 8-dimensional state vector
2. **Action Selection**: Epsilon-greedy policy chooses action
3. **Environment Interaction**: Execute action, receive reward and next state
4. **Memory Storage**: Store experience tuple (s, a, r, s', done)
5. **Batch Learning**: Sample random batch from replay buffer
6. **Q-Target Computation**: Q_target = r + γ * max(Q(s', a'))
7. **Network Update**: Minimize MSE loss between Q_eval and Q_target
8. **Exploration Decay**: Gradually reduce epsilon over time

### **Reward Structure:**
- **+100**: Successful landing between flags
- **-100**: Crash or landing outside boundaries
- **+10**: Each leg ground contact
- **-0.3**: Main engine firing (per frame)
- **-0.03**: Side engine firing (per frame)
- **Distance penalty**: Proportional to distance from landing pad

## 📁 **Project Structure**

```
DQN-Lunar-Lander/
├── main.py                    # Main training script
├── dqn.py                     # DQN agent and neural network
├── lunar_lander.py           # Custom environment (if needed)
├── utils.py                  # Plotting utilities
├── random_lunar_lander.py    # Random baseline comparison
├── requirements.txt          # Python dependencies
├── README.md                # Documentation
├── .gitignore               # Git ignore rules
├── lunar_lander.png         # Training results visualization
└── lunar_lander_random.png  # Random baseline results
```

## 🔬 **Technical Concepts**

### **Reinforcement Learning:**
- **Markov Decision Process (MDP)**
- **Q-Learning** with function approximation
- **Experience Replay** for correlation breaking
- **Temporal Difference (TD)** learning

### **Deep Learning:**
- **Neural Network** approximation of Q-function
- **Backpropagation** for gradient descent
- **Adam optimizer** for adaptive learning rates
- **ReLU activation** functions

### **Hyperparameter Tuning:**
- **Learning Rate**: Controls training speed (0.001)
- **Gamma**: Discount factor for future rewards (0.99)
- **Epsilon Decay**: Exploration-exploitation balance
- **Batch Size**: Training stability vs speed (64)
- **Memory Size**: Experience replay capacity (100,000)

## 📊 **Performance Metrics**

### **Training Objectives:**
- **Average Score**: Target 200+ over 100 episodes
- **Training Stability**: Consistent improvement over time
- **Exploration Efficiency**: Balanced exploration vs exploitation
- **Fuel Efficiency**: Minimize engine usage while landing successfully

### **Evaluation:**
- **Learning Curves**: Score and epsilon progression
- **Success Rate**: Percentage of successful landings
- **Convergence Speed**: Episodes to reach target performance
- **Baseline Comparison**: Performance vs random actions

## 🛠️ **Customization Options**

### **Network Architecture:**
```python
# Modify in dqn.py DeepQNetwork class
self.fc1 = nn.Linear(*self.input_dims, 512)  # Larger hidden layer
self.fc2 = nn.Linear(512, 512)               # Additional layer
self.fc3 = nn.Linear(512, 256)               # Extra depth
self.fc4 = nn.Linear(256, n_actions)         # Output layer
```

### **Training Parameters:**
```python
# Adjust in main.py
n_games = 1000          # More training episodes
agent.eps_dec = 1e-5    # Slower exploration decay
agent.lr = 0.0001       # Lower learning rate
```

## 🚨 **Common Issues & Solutions**

### **Installation Problems:**
```bash
# If Box2D installation fails:
pip install swig
pip install Box2D

# For macOS users:
brew install swig
pip install Box2D
```

### **Training Issues:**
- **Slow Learning**: Increase learning rate or reduce epsilon decay
- **Unstable Performance**: Increase batch size or memory buffer
- **Poor Exploration**: Adjust epsilon parameters
- **Memory Issues**: Reduce memory buffer size or batch size

## 🎓 **Learning Outcomes**

After completing this project, you will understand:

- **Deep Reinforcement Learning** principles and implementation
- **Q-Learning** algorithm and neural network approximation
- **Experience Replay** and its importance for training stability
- **Exploration vs Exploitation** trade-offs in RL
- **PyTorch** framework for deep learning
- **OpenAI Gym** environment interface
- **Physics simulation** and control systems
- **Hyperparameter tuning** for RL algorithms

## 🔗 **References & Resources**

- [Playing Atari with Deep Reinforcement Learning (DQN Paper)](https://arxiv.org/abs/1312.5602)
- [OpenAI Gym Documentation](https://gym.openai.com/)
- [PyTorch Deep Learning Framework](https://pytorch.org/)
- [Reinforcement Learning: An Introduction](http://incompleteideas.net/book/the-book.html)

## 👨‍💻 **Author**

**Alejandra Dutton**
- GitHub: [@AlejandraSof](https://github.com/AlejandraSof)
- Portfolio: [Deep Learning & AI Projects](https://github.com/AlejandraSof)

## 📄 **License**

This project is open source and available under the [MIT License](LICENSE).

---

### 🚀 **Ready to Train Your AI Pilot?**

```bash
git clone https://github.com/AlejandraSof/DQN-Lunar-Lander-.git
cd DQN-Lunar-Lander-
pip install -r requirements.txt
python main.py
```

**Watch your AI learn to land like a pro! 🌙✨**
