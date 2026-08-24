import torch
import torch.nn as nn


class MappingMLP(nn.Module):
    """Maps stereo pixel coordinates to galvanometer aiming angles.

    Default is a small 2×32 net (~1.3k params) sized for a smooth calibration
    warp with a few hundred Phase 1 grid samples.
    """

    def __init__(
        self,
        input_size: int = 4,
        output_size: int = 2,
        hidden_size: int = 32,
        num_hidden: int = 2,
    ):
        super().__init__()
        if num_hidden < 1:
            raise ValueError("num_hidden must be >= 1")
        self.input_size = input_size
        self.output_size = output_size
        self.hidden_size = hidden_size
        self.num_hidden = num_hidden

        layers: list[nn.Module] = []
        in_features = input_size
        for _ in range(num_hidden):
            layers.append(nn.Linear(in_features, hidden_size))
            layers.append(nn.ReLU())
            in_features = hidden_size
        layers.append(nn.Linear(in_features, output_size))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

    def save(self, path: str) -> None:
        torch.save(
            {
                "state_dict": self.state_dict(),
                "input_size": self.input_size,
                "output_size": self.output_size,
                "hidden_size": self.hidden_size,
                "num_hidden": self.num_hidden,
            },
            path,
        )

    @staticmethod
    def _infer_arch_from_state_dict(state_dict: dict) -> tuple[int, int, int, int]:
        """Recover (input, output, hidden, num_hidden) from a legacy flat state_dict."""
        weight_keys = sorted(
            (k for k in state_dict if k.endswith(".weight") and k.startswith("net.")),
            key=lambda k: int(k.split(".")[1]),
        )
        if not weight_keys:
            raise ValueError("state_dict has no Linear weight tensors")
        first = state_dict[weight_keys[0]]
        last = state_dict[weight_keys[-1]]
        input_size = int(first.shape[1])
        hidden_size = int(first.shape[0])
        output_size = int(last.shape[0])
        num_hidden = len(weight_keys) - 1
        return input_size, output_size, hidden_size, num_hidden

    @classmethod
    def load(
        cls,
        path: str,
        input_size: int | None = None,
        output_size: int | None = None,
        hidden_size: int | None = None,
        num_hidden: int | None = None,
    ) -> "MappingMLP":
        raw = torch.load(path, map_location="cpu", weights_only=True)
        if isinstance(raw, dict) and "state_dict" in raw:
            model = cls(
                input_size=int(raw.get("input_size", input_size or 4)),
                output_size=int(raw.get("output_size", output_size or 2)),
                hidden_size=int(raw.get("hidden_size", hidden_size or 32)),
                num_hidden=int(raw.get("num_hidden", num_hidden or 2)),
            )
            model.load_state_dict(raw["state_dict"])
            return model

        # Legacy: bare state_dict from older 3×64 checkpoints.
        inferred_in, inferred_out, inferred_h, inferred_n = cls._infer_arch_from_state_dict(raw)
        model = cls(
            input_size=input_size or inferred_in,
            output_size=output_size or inferred_out,
            hidden_size=hidden_size or inferred_h,
            num_hidden=num_hidden or inferred_n,
        )
        model.load_state_dict(raw)
        return model


if __name__ == "__main__":
    model = MappingMLP()
    dummy_input = torch.randn(1, 4)
    output = model(dummy_input)
    print(f"Output shape: {output.shape}")
    assert output.shape == torch.Size([1, 2]), f"Expected torch.Size([1, 2]), got {output.shape}"
    n = sum(p.numel() for p in model.parameters())
    print(f"Params: {n}")
    print("Output shape confirmed: torch.Size([1, 2])")
