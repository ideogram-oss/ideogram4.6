import weakref

import torch

from ideogram4.autoencoder import AutoEncoder, AutoEncoderParams


def test_encoder_releases_unused_high_resolution_activations():
  params = AutoEncoderParams(resolution=32, ch=32, ch_mult=[1, 2], num_res_blocks=1)
  encoder = AutoEncoder(params).encoder.eval()
  earlier_activations = []

  def remember_output(_module, _args, output):
    earlier_activations.append(weakref.ref(output))

  def check_released(_module, _args):
    assert len(earlier_activations) == 2
    assert all(activation() is None for activation in earlier_activations)

  handles = [
    encoder.conv_in.register_forward_hook(remember_output),
    encoder.down[0].block[0].register_forward_hook(remember_output),
    encoder.mid.block_1.register_forward_pre_hook(check_released),
  ]
  try:
    with torch.inference_mode():
      output = encoder(torch.zeros(1, 3, 32, 32))
    assert output.shape == (1, 64, 16, 16)
  finally:
    for handle in handles:
      handle.remove()
