import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import os

DATA_DIR = 'data'

def plot_results():
    if not os.path.exists(DATA_DIR):
        print("Data directory not found.")
        return

    # Load Data
    df_train = pd.read_csv(f"{DATA_DIR}/train_results.csv")
    df_test = pd.read_csv(f"{DATA_DIR}/test_results.csv")
    #df_test = df_test[df_test['eval_run_idx']==10]

    # Setup Plots
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    
    # 1. Training Curve
    sns.lineplot(
        data=df_train, 
        x='episode', 
        y='return', 
        hue='algorithm', 
        estimator='mean',
        errorbar='sd',  # Standard Deviation for confidence band
        ax=axes[0]
    )
    axes[0].set_title("Training Performance")
    axes[0].set_ylabel("Return")
    axes[0].grid(True, alpha=0.3)
    

    sns.lineplot(
        data=df_test, 
        x='episode', 
        y='return', 
        hue='algorithm', 
        estimator='mean',
        errorbar='sd',
        ax=axes[1]
    )
    axes[1].set_title("Test Performance")
    axes[1].set_ylabel("Return")
    axes[1].grid(True, alpha=0.3)
    plt.ylim([-400, 250])

    plt.tight_layout()
    plt.savefig("lunar_lander_comparison.png")
    plt.show()

if __name__ == "__main__":
    plot_results()