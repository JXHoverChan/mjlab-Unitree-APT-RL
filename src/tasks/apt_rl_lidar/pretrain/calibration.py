"""Dataset-only Go2 feedforward calibration; never read by the deployed APT.

Columns: period [s], lift [m], duty, damping feedforward, contact feedforward,
inertial feedforward, sagittal foot-center offset [m], base clearance [m].
These calibrate setpoint generation, NOT the simulator's fixed physical PD gains.
Every released cache must still pass an independent full-body replay sweep.
"""
import torch


SPEED_KNOTS = (.4, 1., 2., 2.5, 3., 3.7)
TROT_PARAMETERS = (
  (.340380651, .069155788, .609493252, .887315499, .331707498, .521837887, -.034797054, .274922388),
  (.276901609, .043125858, .580258272, 1.321515615, .385417935, .817984873, -.024511602, .278894353),
  (.258345915, .077200091, .563347266, 1.282027230, .677966153, .386680331, .007791518, .265512891),
  (.244367039, .079347368, .514298936, 1.348193313, .982937955, .412543302, .026565311, .260256446),
  (.230388163, .081494646, .465250606, 1.414359396, 1.287909757, .438406272, .045339104, .255000000),
  (.189249968, .075230140, .390084832, 1.191223369, 1.610773596, .307145620, .049334318, .244857460),
)
BOUND_PARAMETERS = (
  (.240419702, .039892422, .464691766, 1.249426208, .702878407, .737015855, -.016313484, .271015140),
  (.240419702, .039892422, .464691766, 1.249426208, .702878407, .737015855, -.016313484, .271015140),
  (.193696343, .046820538, .470438126, 1.059422140, 1.006769720, .595655971, -.003326921, .255542239),
  (.185767063, .063117405, .454331949, .978702828, 1.315805697, .429244132, .036167207, .255321978),
  (.170102361, .067190742, .422261661, .785922865, 1.542619072, .408263138, .059039207, .247169180),
  (.168000000, .084000000, .400000000, .822000000, 1.620000000, .220000000, .032000000, .246000000),
)


def orbit_parameters(vx, is_bound):
  """Continuous speed interpolation for offline orbits, preserving input shape."""
  knots = vx.new_tensor(SPEED_KNOTS)
  values = vx.new_tensor(BOUND_PARAMETERS if is_bound else TROT_PARAMETERS)
  speed = vx.abs().clamp(knots[0], knots[-1])
  index = torch.searchsorted(knots, speed.contiguous(), right=True).clamp(1, len(knots) - 1)
  weight = ((speed - knots[index - 1]) / (knots[index] - knots[index - 1]))[..., None]
  return values[index - 1] + weight * (values[index] - values[index - 1])
