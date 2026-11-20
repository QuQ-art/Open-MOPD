# Copyright 2026 Open-MOPD contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied.
"""Verify contention is recorded without interrupting the default running job."""
import signal
import unittest
from unittest.mock import Mock, patch

from experiments.gpu_interference import observe


class GPUInterferenceTests(unittest.TestCase):
    @patch('experiments.gpu_interference.psutil.Process')
    def test_prelaunch_sample_does_not_hide_running_interference(self, lookup):
        lookup.return_value.pid = 42
        lookup.return_value.name.return_value = 'external'
        lookup.return_value.parents.return_value = []
        process = Mock()
        process.poll.return_value = None
        events = []
        previous, interrupted = observe([42], (), None, 'continue', events, False)
        observe([42], previous, process, 'continue', events, interrupted)
        self.assertEqual(events[0]['pids'], [42])
        process.send_signal.assert_not_called()

    @patch('experiments.gpu_interference.psutil.Process')
    def test_continue_records_without_sending_signal(self, lookup):
        lookup.return_value.pid = 42
        lookup.return_value.name.return_value = 'external'
        lookup.return_value.parents.return_value = []
        process = Mock()
        process.poll.return_value = None
        events = []
        previous, interrupted = observe([42], (), process, 'continue', events, False)
        self.assertEqual(previous, (42,))
        self.assertFalse(interrupted)
        self.assertEqual(events[0]['pids'], [42])
        process.send_signal.assert_not_called()
        observe([42], previous, process, 'continue', events, interrupted)
        self.assertEqual(len(events), 1)
        process.send_signal.assert_not_called()

    @patch('experiments.gpu_interference.psutil.Process')
    def test_interrupt_is_explicit_and_only_sent_once(self, lookup):
        lookup.return_value.pid = 42
        lookup.return_value.name.return_value = 'external'
        lookup.return_value.parents.return_value = []
        process = Mock()
        process.poll.return_value = None
        events = []
        previous, interrupted = observe([42], (), process, 'interrupt', events, False)
        self.assertTrue(interrupted)
        observe([42], previous, process, 'interrupt', events, interrupted)
        process.send_signal.assert_called_once_with(signal.SIGINT)


if __name__ == '__main__':
    unittest.main()
