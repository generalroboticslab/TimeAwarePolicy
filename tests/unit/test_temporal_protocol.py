"""Test actual environment methods without constructing Isaac Gym."""
import ast
from pathlib import Path
from types import SimpleNamespace
import unittest
import torch

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'envs/isaacgymenvs/tasks/base/vec_task.py'


def method(name):
    tree=ast.parse(SOURCE.read_text())
    function=next(n for cls in tree.body if isinstance(cls,ast.ClassDef) for n in cls.body if isinstance(n,ast.FunctionDef) and n.name==name)
    module=ast.Module(body=[function],type_ignores=[])
    scope={'torch':torch}
    exec(compile(ast.fix_missing_locations(module),str(SOURCE),'exec'),scope)
    return scope[name]


class TemporalProtocolTest(unittest.TestCase):
    def test_physical_countdown_matches_modulated_clock_through_switches(self):
        update=method('_update_time_to_end');change=method('update_time_ratio_buf')
        def env(hidden):
            return SimpleNamespace(cfg={'time_ratio':not hidden,'r2_hide_time_ratio':hidden},ctrl_dt=.05,training=True,all_env_ids=torch.arange(2),time_to_end=torch.tensor([4.,4.]),time_ratio_buf=torch.ones(2),prev_time_ratio_buf=torch.ones(2))
        full,physical=env(False),env(True)
        for ratio in (.5,1.,.25,.8,.2):
            r=torch.full((2,),ratio)
            change(full,r);change(physical,r)
            self.assertTrue(torch.allclose(full.time_to_end/full.time_ratio_buf,physical.time_to_end,atol=1e-5))
            for _ in range(7):
                update(full,torch.ones(2,dtype=torch.bool));update(physical,torch.ones(2,dtype=torch.bool))
                self.assertTrue(torch.allclose(full.time_to_end/full.time_ratio_buf,physical.time_to_end,atol=2e-5))
    def test_ratio_only_mask_preserves_remaining_duration(self):
        env=SimpleNamespace(cfg={'time2end':True,'r2_hide_time_ratio':True})
        method('maskout_related')(env)
        self.assertIn('time_ratio',env.maskout_names)
        self.assertNotIn('time_to_end',env.maskout_names)
    def test_thresholds_share_anchor_and_separate_relaxed_commands(self):
        for name,expected in [('constant',[1.,1.]),('linear',[.5,1.]),('quadratic',[.25,1.])]:
            env=SimpleNamespace(cfg={'r2_threshold_rule':name},all_env_ids=torch.arange(2),time_ratio_buf=torch.tensor([.5,1.]),linvel_max_gt_init=torch.ones(2),linvel_max_gt=torch.zeros(2))
            method('update_linvel_gt')(env)
            self.assertTrue(torch.allclose(env.linvel_max_gt,torch.tensor(expected)))

if __name__=='__main__':unittest.main()
