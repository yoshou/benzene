"""XFeat + LightGlue on the board (benzene xfeat_lightglue) against PyTorch for evaluation pairs
(benzene.models.lightglue.device_check). PyTorch runs exported_model.records in device_model.DeviceXFeat (the device's
codes, constants and arithmetic; the post-processing of detectAndCompute in PyTorch fp32), LightGlue in its fp16 mixed
precision.

  python -m benzene.models.xfeat_lightglue.checks.end_to_end dev+fp16 --pairs 0 1 2
  python -m benzene.models.xfeat_lightglue.checks.end_to_end dev+fp16 --all --save device_dev+fp16
  python -m benzene.models.xfeat_lightglue.checks.end_to_end dev+fp16 --all --adaptive --save device_dev+fp16a
      (LighterGlue's point pruning on both sides: benzene xfeat_lightglue --adaptive, the recipe fp16a in PyTorch)
"""

from __future__ import annotations

from ...lightglue.device_check import DeviceCheck
from ..device_model import DeviceXFeat
from ..evaluate import accuracy_evaluation
from ..exported_model import records
from ..paths import BOARD_DIR, WORK
from ..recipes import DEVICE_RECIPE
from ..runner import ADAPTIVE, DESCRIPTOR_DIMENSIONS, load_models, run_pair


class XFeatCheck(DeviceCheck):
    command = "xfeat_lightglue"
    board_work = "xf"
    features = "xf"
    descriptor_dimensions = DESCRIPTOR_DIMENSIONS
    adaptive_help = "LighterGlue's adaptive inference (point pruning)"

    def pytorch_model(self, recipe: str, device: str):
        net, lg = load_models(device)
        pytorch_net = DeviceXFeat(records(net, self.model_file(recipe)), device)
        return (lambda rec, device: run_pair(pytorch_net, lg, rec, device)), lg


if __name__ == "__main__":
    XFeatCheck(accuracy_evaluation, WORK, BOARD_DIR, DEVICE_RECIPE, ADAPTIVE).main()
