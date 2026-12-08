import importlib.util
from pathlib import Path
import unittest


spec = importlib.util.spec_from_file_location(
    "rebench", Path(__file__).with_name("data") / "valhall-y36m/rebench.py")
rebench = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rebench)


VIVO_STATE = """\
AC powered: false
USB powered: true
Wireless powered: false
temperature: 241
Thermal Status: 0
Cached temperatures:
    Temperature{mValue=45.0, mType=0, mName=CPU, mStatus=0}
Current temperatures from HAL:
    Temperature{mValue=26.254, mType=0, mName=CPU, mStatus=0}
    Temperature{mValue=28.3, mType=1, mName=GPU, mStatus=0}
Current cooling devices from HAL:
DisplayDeviceInfo{"internal", touch INTERNAL, type INTERNAL, address {port=0}, state OFF, flags}
DisplayDeviceInfo{"virtual", touch NONE, type VIRTUAL, state ON, flags}
"""


class RebenchConditionsTest(unittest.TestCase):
    def test_physical_display_and_current_hal_temperatures(self):
        state = rebench.parse_device_state(VIVO_STATE)
        self.assertEqual(state["screen"], "OFF")
        self.assertEqual(state["cpu_c"], 26.254)
        self.assertEqual(state["gpu_c"], 28.3)
        self.assertTrue(state["externally_powered"])
        with self.assertRaisesRegex(RuntimeError, "External power detected"):
            rebench.validate_conditions(state, require_unplugged=True)

    def test_cooldown_gate_checks_each_sensor_and_thermal_status(self):
        baseline = rebench.parse_device_state(VIVO_STATE)
        self.assertTrue(rebench.cooled(baseline | {"gpu_c": 31.3}, baseline, 3))
        self.assertFalse(rebench.cooled(baseline | {"gpu_c": 31.4}, baseline, 3))
        self.assertFalse(rebench.cooled(baseline | {"thermal_status": 1}, baseline, 3))
