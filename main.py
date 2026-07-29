import torch

from decoder import DecoderBlock
from positional_encoding import PositionalEncoding


def count_parameters(model):
    """
    Count trainable parameters.
    """
    return sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )


def main():

    # --------------------------------------------------
    # Configuration
    # --------------------------------------------------

    batch_size = 2
    sequence_length = 10
    d_model = 512
    num_heads = 8
    hidden_dim = 2048
    dropout = 0.1

    # --------------------------------------------------
    # Device
    # --------------------------------------------------

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print("=" * 60)
    print("Transformer Decoder Block")
    print("=" * 60)

    print(f"Device              : {device}")
    print(f"Batch Size          : {batch_size}")
    print(f"Sequence Length     : {sequence_length}")
    print(f"Embedding Size      : {d_model}")
    print(f"Attention Heads     : {num_heads}")
    print(f"Hidden Dimension    : {hidden_dim}")
    print()

    # --------------------------------------------------
    # Random Input
    # --------------------------------------------------

    x = torch.randn(
        batch_size,
        sequence_length,
        d_model
    ).to(device)

    # --------------------------------------------------
    # Positional Encoding
    # --------------------------------------------------

    positional_encoding = PositionalEncoding(
        d_model=d_model,
        dropout=dropout
    ).to(device)

    x = positional_encoding(x)

    # --------------------------------------------------
    # Decoder Block
    # --------------------------------------------------

    decoder = DecoderBlock(
        d_model=d_model,
        num_heads=num_heads,
        hidden_dim=hidden_dim,
        dropout=dropout
    ).to(device)

    # --------------------------------------------------
    # Forward Pass
    # --------------------------------------------------

    output = decoder(x)

    # --------------------------------------------------
    # Results
    # --------------------------------------------------

    print("=" * 60)
    print("Execution Completed Successfully")
    print("=" * 60)

    print(f"Input Shape         : {x.shape}")
    print(f"Output Shape        : {output.shape}")
    print()

    print(f"Model Parameters    : {count_parameters(decoder):,}")
    print()

    print("Decoder Architecture")
    print(decoder)

    print("=" * 60)


if __name__ == "__main__":
    main()