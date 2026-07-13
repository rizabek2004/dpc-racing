import json
import matplotlib.pyplot as plt

# Load JSON
def main():
    with open("RPCModel_Racing/loss_history.json", "r") as f:
        data = json.load(f)

    train_loss = data["train_loss"]
    test_loss = data["test_loss"]

    epochs = range(1, len(train_loss) + 1)

    # Create 2 subplots
    fig, axes = plt.subplots(2, 1, figsize=(8, 8))

    # --- Train Loss ---
    axes[0].plot(epochs, train_loss, color="blue", marker="o")
    axes[0].set_title("Train Loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].grid(True)

    # --- Test Loss ---
    axes[1].plot(epochs, test_loss, color="red", marker="o")
    axes[1].set_title("Test Loss")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Loss")
    axes[1].grid(True)

    # Adjust spacing
    plt.tight_layout()

    # Save figure
    plt.savefig("RPCModel_Racing/loss_plot.png", dpi=300)

    print("Plot saved as RPCModel_Racing/loss_plot.png")

    # Optional: still display the plot
    # plt.show()

if __name__ == "__main__":
    main()