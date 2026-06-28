from __future__ import annotations

import os
import sys
from pathlib import Path
import unittest

import torch


ROOT = Path(__file__).resolve().parents[1]
STRUJEPA_ROOT = Path(os.environ.get("STRUJEPA_ROOT", "${STRUJEPA_ROOT}"))
for path in (ROOT / "core", STRUJEPA_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from dynabert_baseline.trainer import DynaBERTTrainer  # noqa: E402
from elastic_method.core.subnet import select_depth_indices  # noqa: E402
from elastic_method.core.structures import ElasticizationSpec, ForwardResult, StructureMaskDescriptor  # noqa: E402


def result(outputs: list[float], *, residual: float = 1000.0) -> ForwardResult:
    traces = [
        {
            "layer_index": index,
            "output": torch.tensor([value]),
            "attention_residual": torch.tensor([residual]),
            "ffn_residual": torch.tensor([residual]),
        }
        for index, value in enumerate(outputs)
    ]
    return ForwardResult(
        model_output=torch.zeros(1),
        encoder_state=None,
        structure_mask=StructureMaskDescriptor(1.0, 1.0, len(outputs), tuple(range(len(outputs))), 1, 1),
        aux={"block_traces": traces},
    )


class OriginalDynaBERTAlignmentTest(unittest.TestCase):
    def setUp(self) -> None:
        self.trainer = object.__new__(DynaBERTTrainer)
        self.trainer.device = torch.device("cpu")

    def test_width_hidden_loss_uses_only_layer_outputs_and_sums(self) -> None:
        student = result([0.0, 0.0])
        teacher = result([1.0, 2.0])
        loss = self.trainer._hidden_loss(student, teacher, phase="width")
        self.assertEqual(float(loss), 5.0)

    def test_depth_hidden_loss_matches_teacher_interval_boundaries(self) -> None:
        student = result([0.0, 0.0])
        teacher = result([1.0, 2.0, 3.0, 4.0])
        loss = self.trainer._hidden_loss(student, teacher, phase="depth")
        self.assertEqual(float(loss), 20.0)

    def test_original_every_other_layer_indices(self) -> None:
        previous = os.environ.get("STRUJEPA_DEPTH_SELECTION")
        os.environ["STRUJEPA_DEPTH_SELECTION"] = "dynabert_original"
        try:
            self.assertEqual(select_depth_indices(total_layers=8, active_layers=4), [0, 2, 4, 6])
            self.assertEqual(select_depth_indices(total_layers=8, active_layers=2), [0, 4])
        finally:
            if previous is None:
                os.environ.pop("STRUJEPA_DEPTH_SELECTION", None)
            else:
                os.environ["STRUJEPA_DEPTH_SELECTION"] = previous

    def test_validation_grid_matches_the_active_training_stage(self) -> None:
        self.trainer.spec = ElasticizationSpec(
            stack_path="layers",
            block_family="perceiver_io",
            width_multipliers=(1.0, 0.5, 0.25),
            depth_multipliers=(1.0, 0.5, 0.25),
            width_only_epochs=0,
        )
        width_subnets = self.trainer.validation_subnets("width")
        depth_subnets = self.trainer.validation_subnets("depth")
        self.assertEqual(
            [(subnet.width_multiplier, subnet.depth_multiplier) for subnet in width_subnets],
            [(1.0, 1.0), (0.5, 1.0), (0.25, 1.0)],
        )
        self.assertEqual(len(depth_subnets), 9)


if __name__ == "__main__":
    unittest.main()
