"""Run the original calibration protocol with unambiguous compute accounting."""
from __future__ import annotations
import json
from pathlib import Path
import time
from projects.TimeAwarePolicy.eval import TimeAwarePolicyEvaluator
from projects.TimeAwarePolicy.arguments.evaluation import get_args


class MeasuredCalibration(TimeAwarePolicyEvaluator):
    def _setup_metrics(self):
        super()._setup_metrics()
        self.actual_successes=0

    def update_episode_metrics(self,terminal_index,infos):
        successes=super().update_episode_metrics(terminal_index,infos)
        self.actual_successes+=int(successes)
        return successes

    def save_results(self,num_episodes,machine_time,num_eps_recorded,infos):
        start=time.perf_counter()
        super().save_results(num_episodes,machine_time,num_eps_recorded,infos)
        env=self.envs
        bank=Path(self.args.trajectory_dir)/'init_configs.json'
        data=json.loads(bank.read_text())
        payload={
            'actual_completed_rollout_attempts':int(num_episodes),
            'actual_successful_rollouts':self.actual_successes,
            'completed_valid_configuration_pool':int(num_eps_recorded),
            'retained_reference_configurations':len(data['time_used']),
            'required_successes_per_configuration':int(env.save_threshold),
            'collection_wall_seconds':float(machine_time),
            'serialization_and_selection_wall_seconds':time.perf_counter()-start,
            'control_steps':int(env.control_steps),
            'control_environment_interactions':int(env.control_steps)*int(env.num_envs),
            'physics_environment_steps':int(env.control_steps)*int(env.num_envs)*int(env.num_inter_steps)*int(env.control_freq_inv),
            'parallel_environments':int(env.num_envs),
            'notes':'Completed-attempt counters include failures and partial-progress successes; simulation-step totals also include unfinished parallel trajectories. Legacy CSV success averages may contain a bounded buffer; this direct ledger is the cost-accounting source.'
        }
        path=Path(self.args.trajectory_dir)/'calibration_measurements.json'
        path.write_text(json.dumps(payload,indent=2)+'\n')
        print('CALIBRATION_MEASUREMENTS',json.dumps(payload),flush=True)


def main():
    args=get_args()
    if args.saving:
        Path(args.json_file_path).write_text(json.dumps(vars(args),indent=2)+'\n')
    MeasuredCalibration(args).run()

if __name__=='__main__':main()
