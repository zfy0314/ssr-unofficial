import threading,time,unittest
from concurrent.futures import ThreadPoolExecutor
from ssr_mars.dedup import SingleFlight

class Contracts(unittest.TestCase):
    def test_group_pipeline_single_owner_and_delayed_cache(self):
        coordinator=SingleFlight()
        calls=[]
        barrier=threading.Barrier(4)
        def work():
            calls.append('retrieve+summarize')
            time.sleep(.1)
            return 'same observation'
        def request(_):
            barrier.wait()
            return coordinator.run(('group1','query'),work)
        with ThreadPoolExecutor(4) as pool:
            self.assertEqual(list(pool.map(request,range(4))),['same observation']*4)
        self.assertEqual(coordinator.run(('group1','query'),work),'same observation')
        self.assertEqual(len(calls),1)
        coordinator.run(('group2','query'),work)
        self.assertEqual(len(calls),2)

    def test_failure_is_shared_without_retry_amplification(self):
        coordinator=SingleFlight()
        calls=[]
        def work():
            calls.append(1)
            raise RuntimeError('retriever unavailable')
        for _ in range(4):
            with self.assertRaisesRegex(RuntimeError,'retriever unavailable'):
                coordinator.run(('group','query'),work)
        self.assertEqual(len(calls),1)

        self.assertEqual(coordinator.stats['failures'],1)

    def test_candidate_gradient_and_behavior_denominator(self):
        import torch
        from verl.parallel_reasoning_decoding.candidate_ppo_override import apply_candidate_override
        raw=torch.tensor([[-2.,-4.,-.3]],requires_grad=True)
        old=torch.tensor([[-.7,0.,-.25]])
        mask=torch.tensor([[1,0,1]])
        means=[-3.2,-2.8,-3.5,-3.7,-4.,-4.2]
        span=[[dict(rel_start=0,K=2,chosen_idx=0,all_mean_lp_old=means,temperature=1.)]]
        lp,oldlp,_,_=apply_candidate_override(raw,old,mask,span,backend_skew_refresh=False,grad_scale_K=False)
        manual=torch.tensor(means,dtype=torch.float64)
        manual[0]=raw.double()[0,:2].mean()
        reference=manual.log_softmax(0)[0]
        self.assertAlmostEqual(float(lp[0,0].detach()),float(reference.detach()),places=5)
        self.assertAlmostEqual(float(oldlp[0,0]),float(torch.tensor(means).log_softmax(0)[0]),places=5)
        g=torch.autograd.grad(lp[0,0],raw,retain_graph=True)[0]
        expected=torch.autograd.grad(reference,raw)[0]
        torch.testing.assert_close(g,expected)
        self.assertEqual(float(g[0,2]),0.)
        self.assertEqual(float(lp[0,2]),float(raw[0,2]))


if __name__=='__main__':
    unittest.main()
