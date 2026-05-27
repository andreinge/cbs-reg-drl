import json
import os
import matplotlib.pyplot as plt
import numpy as np

def generate_plot(episode, folder='tmp', y_limit=0.18):
    json_path = os.path.join(folder, f"data_{episode}.json")
    
    if not os.path.exists(json_path):
        print(f"Error: Could not find {json_path}")
        return

    # Load the data
    with open(json_path, 'r') as f:
        data = json.load(f)
    support = np.array(data["support"])
    distCDRL = np.array(data["distCDRL"])
    distSOK = np.array(data["distSOK"])
    x = np.array(data["x"])
    exact_dist = np.array(data["exact_dist"])
    
    meanCDRL = data["meanCDRL"]
    meanSOK = data["meanSOK"]
    meanExact = data["meanExact"]
    width = data["width"]

    fig, ax = plt.subplots(figsize=(18, 6))
    ax.bar(support, distCDRL, width=width, color='#1f77b4', edgecolor='darkblue', 
           alpha=0.5, label=r'CDRL projection operator ($\Pi_C$)')
    
    ax.bar(support, distSOK, width=width, color='#ff7f0e', edgecolor='darkorange', 
           alpha=0.5, hatch='\\\\', label=r'CBS $\alpha$-smoothing operator ($\Psi_\alpha$)')

    ax.plot(x, exact_dist, 'k--', linewidth=2, label='True distribution')
    
    ax.axvline(meanCDRL, color='#1f77b4', linestyle='-', linewidth=2)
    ax.axvline(meanSOK, color='#ff7f0e', linestyle='-', linewidth=2)
    ax.axvline(meanExact, color='black', linestyle=':', linewidth=2)
    
    ax.set_title(None)
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, y_limit)
    ax.set_xlim(support[0], support[-1]) 
    
    ax.legend(loc='upper right') 

    plt.tight_layout()
    
    save_path = os.path.join(folder, f"img_{episode}.png")
    plt.savefig(save_path)
    print(f"Hooray: {save_path} was generated!")

if __name__ == "__main__":
    # change to what plot to generate the image of
    TARGET_EPISODE = 900 
    generate_plot(TARGET_EPISODE)