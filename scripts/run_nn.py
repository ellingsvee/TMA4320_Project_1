"""Script for training and plotting the NN model."""

import os

import matplotlib.pyplot as plt
import numpy as np
from viz import create_animation, plot_snapshots

from project import (
    generate_training_data,
    load_config,
    predict_grid,
    train_nn,
)


def main():
    cfg = load_config("config.yaml")

    #######################################################################
    # Oppgave 4.4: Start
    #######################################################################

    print("Generating training data from FDM...")
    x, y, t, T_fdm, sensor_data = generate_training_data(cfg)

    print("Training neural network...")
    nn_params, losses = train_nn(sensor_data, cfg)

    # Plot loss history
    os.makedirs("output/nn", exist_ok=True)
    plt.figure(figsize=(8, 5))
    for name, values in losses.items():
        if len(values) == 0:
            continue
        plt.plot(np.asarray(values), label=name)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("NN training losses")
    plt.yscale("log")
    plt.legend()
    loss_path = "output/nn/nn_losses.png"
    plt.savefig(loss_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"Saved: {loss_path}")

    print("\nPredicting on full grid...")
    T_pred = predict_grid(nn_params, x, y, t, cfg)

    print("\nGenerating NN visualizations...")
    plot_snapshots(
        x,
        y,
        t,
        T_pred,
        title="NN",
        save_path="output/nn/nn_snapshots.png",
    )
    create_animation(
        x,
        y,
        t,
        T_pred,
        title="NN",
        save_path="output/nn/nn_animation.gif",
    )

    #######################################################################
    # Oppgave 4.4: Slutt
    #######################################################################


if __name__ == "__main__":
    main()
