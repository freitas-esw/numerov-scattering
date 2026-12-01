"""Command-line entry point: tune a potential to a target (a_s, r_eff)."""

import json

from absl import app
from absl import flags
from absl import logging

from src import numerov

FLAGS = flags.FLAGS
flags.DEFINE_float('dx', 0.00001, 'Grid spacing')
flags.DEFINE_string('pot', 'poschl-teller', 'Scattering potential')
flags.DEFINE_float('a_s', 1.0, 'Target scattering length')
flags.DEFINE_float('r_eff', 1.0, 'Target effective range')


def main(_):

  # Log the configuration of this run.
  cfg = {f.name: f.value for f in FLAGS.get_key_flags_for_module(__name__)}
  logging.info('Configuration parameters:\n%s\n', json.dumps(cfg, indent=2))

  numerov.run(FLAGS)


if __name__ == '__main__':
  app.run(main)
