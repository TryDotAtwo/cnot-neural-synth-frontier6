use super::{FullGraphTrainingSession, TrainingSessionReport};
use crate::device_feature_plan::DeviceFeaturePlan;
use crate::nn_training::TchTrainingError;
use crate::objective::{DeviceTrainingReplica, FullGraphObjectiveRunner};
use std::collections::HashMap;

impl FullGraphTrainingSession<'_> {
    /// Use the same pinned session/checkpoint lifecycle, with the resident
    /// primitive objective and optimizer for every update between checkpoints.
    pub fn run_device_attempts(
        &mut self,
        attempts: u64,
        plans: HashMap<u32, DeviceFeaturePlan>,
    ) -> Result<TrainingSessionReport, TchTrainingError> {
        if attempts == 0 {
            return Err(TchTrainingError::Invalid(
                "training session must request at least one attempt",
            ));
        }
        let start_progress = self.trainer.progress();
        let mut runner = crate::stage_profile::measure("prepare_records_and_layouts", || {
            FullGraphObjectiveRunner::new(
                self.objective,
                self.model,
                self.variables,
                self.registry,
                self.dataset.train.records(),
                self.admission,
            )
            .and_then(|r| r.into_device(plans))
        })
        .map_err(TchTrainingError::Objective)?;
        let mut remaining = attempts;
        let mut timing = super::TrainingSessionTiming::default();
        loop {
            let count = remaining.min(self.config.checkpoint_every_attempts);
            let before = self.trainer.progress();
            let started = std::time::Instant::now();
            let last_step = crate::stage_profile::measure("interval_bookkeeping", || {
                runner.run_interval(self.trainer, count, self.config.batch_size)
            })?;
            timing.update_seconds += started.elapsed().as_secs_f64();
            if self.require_all_updates && self.trainer.progress().accepted - before.accepted != count {
                return Err(TchTrainingError::Invalid("training interval did not accept every update"));
            }
            let started = std::time::Instant::now();
            let final_checkpoint = crate::stage_profile::measure("checkpoint_write", || {
                runner
                    .source
                    .save_checkpoint(self.trainer, self.store, false)
            })?;
            timing.checkpoint_seconds += started.elapsed().as_secs_f64();
            remaining -= count;
            if remaining == 0 {
                return Ok(TrainingSessionReport {
                    start_progress,
                    end_progress: self.trainer.progress(),
                    last_step,
                    final_checkpoint,
                    timing,
                });
            }
        }
    }

    /// Train on multiple CUDA devices while keeping one sampler, optimizer, and
    /// checkpoint owner on the master device.
    pub fn run_device_data_parallel_attempts(
        &mut self,
        attempts: u64,
        plans: HashMap<u32, DeviceFeaturePlan>,
        replicas: Vec<DeviceTrainingReplica<'_>>,
    ) -> Result<TrainingSessionReport, TchTrainingError> {
        if attempts == 0 {
            return Err(TchTrainingError::Invalid(
                "training session must request at least one attempt",
            ));
        }
        let start_progress = self.trainer.progress();
        let mut runner = crate::stage_profile::measure("prepare_records_and_layouts", || {
            FullGraphObjectiveRunner::new(
                self.objective,
                self.model,
                self.variables,
                self.registry,
                self.dataset.train.records(),
                self.admission,
            )
            .and_then(|r| {
                r.into_data_parallel(plans, replicas)
            })
        })
        .map_err(TchTrainingError::Objective)?;
        let mut remaining = attempts;
        let mut timing = super::TrainingSessionTiming::default();
        loop {
            let count = remaining.min(self.config.checkpoint_every_attempts);
            let before = self.trainer.progress();
            let started = std::time::Instant::now();
            let last_step = crate::stage_profile::measure("interval_bookkeeping", || {
                runner.run_interval(self.trainer, count, self.config.batch_size)
            })?;
            timing.update_seconds += started.elapsed().as_secs_f64();
            if self.require_all_updates && self.trainer.progress().accepted - before.accepted != count {
                return Err(TchTrainingError::Invalid("training interval did not accept every update"));
            }
            let started = std::time::Instant::now();
            let final_checkpoint = crate::stage_profile::measure("checkpoint_write", || {
                runner
                    .source
                    .save_checkpoint(self.trainer, self.store, false)
            })?;
            timing.checkpoint_seconds += started.elapsed().as_secs_f64();
            remaining -= count;
            if remaining == 0 {
                return Ok(TrainingSessionReport {
                    start_progress,
                    end_progress: self.trainer.progress(),
                    last_step,
                    final_checkpoint,
                    timing,
                });
            }
        }
    }
}
