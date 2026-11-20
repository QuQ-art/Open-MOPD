# Copyright 2026 Open-MOPD contributors
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied.
"""Record GPU contention without stopping an experiment unless explicitly selected."""
import signal
import time

import psutil


def observe(foreign, previous, process, policy, events, interrupt_sent):
    # A sample taken before Popen must not suppress the first running sample.
    if process is None or process.poll() is not None:
        return (), interrupt_sent
    current = tuple(foreign)
    if foreign:
        if current != previous:
            ancestry = {}
            for pid in foreign:
                try:
                    suspect = psutil.Process(pid)
                    ancestry[str(pid)] = [{'pid': item.pid, 'name': item.name()}
                                          for item in [suspect, *suspect.parents()]]
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    ancestry[str(pid)] = []
            events.append({'timestamp': time.time(), 'pids': foreign, 'ancestry': ancestry})
            print(f'External GPU processes detected: {foreign}; policy={policy}', flush=True)
        if policy == 'interrupt' and not interrupt_sent:
            process.send_signal(signal.SIGINT)
            interrupt_sent = True
    return current, interrupt_sent
