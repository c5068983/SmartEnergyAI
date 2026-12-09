import torch
import torch.nn as nn


class EnergyCNN(nn.Module):

    def __init__(self):

        super().__init__()

        self.network = nn.Sequential(

            # First convolutional layer
            nn.Conv1d(
                in_channels=1,
                out_channels=32,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            # Second convolutional layer
            nn.Conv1d(
                in_channels=32,
                out_channels=64,
                kernel_size=3,
                padding=1
            ),

            nn.ReLU(),

            # Flatten feature maps
            nn.Flatten(),

            # Fully connected hidden layer
            nn.Linear(64 * 48, 128),

            nn.ReLU(),

            # Reduce overfitting
            nn.Dropout(p=0.2),

            # Final prediction layer
            nn.Linear(128, 48)
        )

    def forward(self, x):

        return self.network(x)


# Test CNN architecture
if __name__ == "__main__":

    torch.manual_seed(42)

    model = EnergyCNN()

    print("CNN ARCHITECTURE")
    print("=" * 60)

    print(model)

    # Simulate one batch of input data
    X = torch.randn(64, 1, 48)

    model.eval()

    with torch.no_grad():

        output = model(X)

    print("\nDIMENSION VERIFICATION")
    print("=" * 60)

    print("Input shape:", X.shape)
    print("Output shape:", output.shape)

    assert output.shape == (64, 48)

    # Calculate trainable parameters
    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print("\nTrainable parameters:", parameters)

    print(
        "MPS available:",
        torch.backends.mps.is_available()
    )

    print("\nCNN architecture verification completed.")