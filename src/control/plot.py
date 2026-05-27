import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from matplotlib.patches import ConnectionPatch
import os
from matplotlib import rcParams
from matplotlib import rc

DATA_DIR = 'tmp'
TAG = 'run1'

sns.set_style("white")

rcParams['legend.loc'] = 'best'
rcParams['pdf.fonttype'] = 42
rcParams['ps.fonttype'] = 42
rc('text', usetex=False)

def plot_results(window_size=10): 
    if not os.path.exists(DATA_DIR):
        print("Data directory not found.")
        return

    df = pd.read_csv(f"{DATA_DIR}/train_results_SOK_{TAG}.csv")
    df2 = pd.read_csv(f"{DATA_DIR}/train_results_CDRL_{TAG}.csv")
    df = pd.concat([df, df2])
    
    # ROlling average
    df['MA'] = df.groupby('algorithm')['return'].transform(
        lambda x: x.rolling(window=window_size, min_periods=1).mean()
    )

    label_map = {
        'SOK': r'CBS $\alpha$-smoothing operator ($\Psi_\alpha$)',
        'CDRL': r'CDRL projection operator ($\Pi_C$)' 
    }
    df['algorithm'] = df['algorithm'].replace(label_map)


    fig, axes = plt.subplots(1, 2, figsize=(12, 6), gridspec_kw={'width_ratios': [1.6, 1]})
    plt.subplots_adjust(wspace=0.07)
    
    sns.lineplot(
        data=df, 
        x='episode', 
        y='MA', 
        hue='algorithm', 
        estimator='mean',
        style='algorithm',     
        dashes=[(2, 2), ""],
        errorbar=('se', 3),
        ax=axes[0]
    )
    axes[0].set_ylabel(f"Return MA{window_size}")
    axes[0].set_xlabel("Episode")
    axes[0].grid(True, alpha=0.3)
    axes[0].set_xlim([25, 300])
    axes[0].set_ylim([-125, 225])
    axes[0].get_legend().set_title(None)

    sns.lineplot(
        data=df, 
        x='episode', 
        y='MA',
        hue='algorithm', 
        estimator='mean',
        style='algorithm',     
        dashes=[(2, 2), ""],
        errorbar=('se', 3),
        ax=axes[1],
        legend=False
    )
    axes[1].set_ylabel(None)
    axes[1].set_xlabel("Episode")
    axes[1].grid(True, alpha=0.3)
    
    zoom_x_min, zoom_x_max = 35, 115
    zoom_y_min, zoom_y_max = -100, 90
    axes[1].set_xlim([zoom_x_min, zoom_x_max])
    axes[1].set_ylim([zoom_y_min, zoom_y_max])
    axes[0].add_patch(plt.Rectangle((zoom_x_min, zoom_y_min), zoom_x_max - zoom_x_min, zoom_y_max - zoom_y_min, 
                                    fill=False, color="black", ls="--"))

    con1 = ConnectionPatch(xyA=(zoom_x_max, zoom_y_max), xyB=(zoom_x_min, zoom_y_max), 
                           coordsA="data", coordsB="data", axesA=axes[0], axesB=axes[1], color="black", ls="--")
    con2 = ConnectionPatch(xyA=(zoom_x_max, zoom_y_min), xyB=(zoom_x_min, zoom_y_min), 
                           coordsA="data", coordsB="data", axesA=axes[0], axesB=axes[1], color="black", ls="--")
    axes[0].add_artist(con1)
    axes[0].add_artist(con2)

    plt.tight_layout()
    plt.savefig("lunar_lander_MA.png")
    plt.show()

if __name__ == "__main__":
    plot_results(window_size=10)