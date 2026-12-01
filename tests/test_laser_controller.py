import time
import unittest

import app as app_module
from laser_controller import AlarmRecord, LaserSimulator, LaserState


class LaserControllerTests(unittest.TestCase):
    def setUp(self):
        self.sim = LaserSimulator()

    def tearDown(self):
        self.sim.disconnect()

    def test_estop_rejected_when_disconnected(self):
        self.assertEqual(self.sim.status.state, LaserState.DISCONNECTED)
        self.assertFalse(self.sim.emergency_stop())
        self.assertEqual(self.sim.status.state, LaserState.DISCONNECTED)
        self.assertFalse(self.sim.reset())
        self.assertFalse(self.sim.start_laser())

    def test_get_logs_limit_zero_returns_empty(self):
        self.sim._add_log("info", "hello")
        self.assertEqual(self.sim.get_logs(limit=0), [])
        self.assertEqual(len(self.sim.get_logs(limit=10)), 1)

    def test_history_includes_id_and_setpoint_and_since_id(self):
        self.assertTrue(self.sim.connect())
        self.assertTrue(self.sim.set_params(power=65.0))
        deadline = time.time() + 2.5
        while time.time() < deadline and len(self.sim.get_history()) < 2:
            time.sleep(0.1)
        history = self.sim.get_history()
        self.assertGreaterEqual(len(history), 2)
        self.assertIn("id", history[0])
        self.assertIn("power_setpoint", history[0])
        first_id = history[0]["id"]
        delta = self.sim.get_history(since_id=first_id)
        self.assertTrue(all(p["id"] > first_id for p in delta))
        self.assertEqual(len(delta), len(history) - 1)

    def test_clear_alarms_and_clear_logs(self):
        self.sim.status.alarms.append(
            AlarmRecord(timestamp=time.time(), code="A1", message="old", level="warning", cleared=True)
        )
        self.sim.status.alarms.append(
            AlarmRecord(timestamp=time.time(), code="A2", message="active", level="error", cleared=False)
        )
        removed = self.sim.clear_alarms()
        self.assertEqual(removed, 1)
        self.assertEqual([a.code for a in self.sim.status.alarms], ["A2"])

        self.sim._add_log("info", "temp log")
        self.sim.clear_logs()
        self.assertEqual(self.sim.get_logs(), [])

    def test_invalid_params_raise_value_error(self):
        with self.assertRaises(ValueError):
            self.sim.set_params(power="bad")
        with self.assertRaises(ValueError):
            self.sim.set_params(mode="INVALID")
        with self.assertRaises(ValueError):
            self.sim.set_params(unknown_key=1)


class LaserApiTests(unittest.TestCase):
    def setUp(self):
        app_module._laser.disconnect()
        app_module._laser.clear_logs()
        self.client = app_module.app.test_client()

    def tearDown(self):
        app_module._laser.disconnect()

    def test_invalid_inputs_return_400_instead_of_500(self):
        r1 = self.client.post("/api/laser/connect", json={"baudrate": "bad"})
        self.assertEqual(r1.status_code, 400)

        r2 = self.client.post("/api/laser/set_param", json={"power": "bad"})
        self.assertEqual(r2.status_code, 400)

        r3 = self.client.get("/api/laser/logs?limit=abc")
        self.assertEqual(r3.status_code, 400)

        r4 = self.client.get("/api/laser/history?since_id=abc")
        self.assertEqual(r4.status_code, 400)

    def test_clear_endpoints(self):
        r1 = self.client.post("/api/laser/clear_alarms")
        self.assertEqual(r1.status_code, 200)
        self.assertTrue(r1.get_json()["ok"])

        r2 = self.client.post("/api/laser/clear_logs")
        self.assertEqual(r2.status_code, 200)
        self.assertTrue(r2.get_json()["ok"])


if __name__ == "__main__":
    unittest.main()
