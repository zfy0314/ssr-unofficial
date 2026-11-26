import unittest
from ssr_mars.monitor import gpu_process_rows,optional_gpu_number


class GpuMonitorTests(unittest.TestCase):
    def test_unavailable_peer_does_not_discard_owned_gpu_memory(self):
        raw='GPU-peer, [N/A], [N/A]\nGPU-aux, 12, 91848\nGPU-actor, 13, 31976\nGPU-peer2, 14, [N/A]\n'
        rows,unavailable=gpu_process_rows(raw,{12:'aux',13:'rollout'})
        self.assertEqual(rows,[dict(uuid='GPU-aux',pid=12,mib=91848,role='aux'),
                               dict(uuid='GPU-actor',pid=13,mib=31976,role='rollout')])
        self.assertEqual(len(unavailable),2)
        self.assertIsNone(optional_gpu_number('[N/A]'))
        self.assertEqual(optional_gpu_number('99'),99.)
