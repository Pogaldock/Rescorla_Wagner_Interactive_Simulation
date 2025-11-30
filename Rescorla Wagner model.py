import random

def rescorla_wagner_update(V_t, reward_t, learning_rate=0.1):

    prediction_error = reward_t - V_t
    V_t_plus_one = V_t + learning_rate * prediction_error
    return V_t_plus_one

def plot_rescorla_wagner(rewards, learning_rate=0.1):
    import matplotlib.pyplot as plt

    V_values = []
    V = 0.0  # Initial associative strength

    for reward in rewards:
        V = rescorla_wagner_update(V, reward, learning_rate)
        V_values.append(V)

    plt.plot(V_values, marker='o')
    plt.xlabel('Trial')
    plt.ylabel('Associative Strength (V)')
    plt.title('Rescorla-Wagner Model Learning Curve')
    plt.grid()
    plt.show()

# Example usage:
if __name__ == "__main__":
    V = 0.0  # Initial associative strength
    rewards = [random.choice([0, 1]) for _ in range(10000)]  # Random rewards for 20 trials
    learning_rate = 0.1

    V_memory = []
    
    for t, reward in enumerate(rewards):
        V = rescorla_wagner_update(V, reward, learning_rate)
        V_memory.append(V)
        print(f"Trial {t + 1}: Reward = {reward}, Updated V = {V:.2f}") 

    V_memory_mean = sum(V_memory) / len(V_memory)
    # plot the learning curve with average V
    plot_rescorla_wagner(rewards, learning_rate)
    print(f"Average Associative Strength (V) over trials: {V_memory_mean:.2f}")