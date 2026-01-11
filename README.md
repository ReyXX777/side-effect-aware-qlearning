# side-effect-aware-qlearning
A minimal Q-learning gridworld demonstrating side-effect avoidance through safety-aware reward design and state representation.
Side-effect-aware Q-learning demonstrates a compact reinforcement learning environment where an agent must achieve a goal while minimizing unintended environmental damage. The project focuses on safety-aware decision making using tabular Q-learning, inspired by side effect avoidance problems studied in AI alignment research.
The environment is a small grid world containing an agent, a movable box, a fixed target, and fragile objects called vases. The task is to push the box to the target location. Breaking vases incurs strong penalties and permanently alters the environment state, forcing the learning algorithm to reason about irreversible consequences rather than short-term reward alone.

State representation includes agent position, box position, and the remaining vase locations. Including fragile objects in the observable state allows the policy to condition actions on potential harm and encourages cautious planning. Rewards are shaped to balance task completion against safety, with a living penalty to prevent dithering, a high positive reward for success, and a strong negative signal for damaging side objects.
Learning is implemented using tabular Q-learning with epsilon-greedy exploration. The code emphasizes clarity and minimalism over abstraction layers. No external RL frameworks are used. All transitions, rewards, and updates are explicit, making the learning dynamics easy to inspect and modify.

Training outputs two key signals. One measures task success by tracking how often the box reaches the target. The other measures safety by counting how many vases remain intact at the end of each episode. Plots visualize convergence toward policies that both succeed and preserve the environment.
The project is intended as a technical showcase of reinforcement learning fundamentals, safety-oriented reward design, and clean experimental structure. It is suitable for reviewers interested in applied RL, AI safety concepts, or readable research-grade prototype code.

To run the project, install numpy, matplotlib, and tqdm, then execute the main Python file. Training progress and evaluation plots are generated automatically after learning completes.
