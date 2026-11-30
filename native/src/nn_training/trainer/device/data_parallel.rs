//! Synchronous CUDA data parallelism with one sampler and one AdamW owner.

use super::{DeviceUpdateLoss, FlatAdamW, NeuralTrainer, StepOutcome, TchTrainingError};
use crate::model::FusionDistanceField;
use crate::training::{partition_batch, RankWork};
use std::sync::mpsc::{sync_channel, SyncSender};
use tch::{nn::VarStore, Device, Kind, Tensor};

struct RankBatch {
    work: RankWork,
    attempt: u64,
    batch_size: usize,
}

struct RankResult<A> {
    gradient: Tensor,
    defined: Vec<bool>,
    data: DeviceUpdateLoss,
    audits: Vec<(usize, A)>,
}

impl NeuralTrainer {
    pub(crate) fn run_device_data_parallel_block<A, R>(
        &mut self,
        model: &FusionDistanceField,
        variables: &VarStore,
        replicas: &mut [(R, &VarStore)],
        attempts: u64,
        batch_size: usize,
        sequential: bool,
        mut primary_objective: impl FnMut(&[usize], u64, usize) -> Result<(DeviceUpdateLoss, A), String>,
        commit_audit: impl FnOnce(&[A]) -> Result<(), TchTrainingError>,
    ) -> Result<StepOutcome, TchTrainingError>
    where
        A: Send,
        R: FnMut(&[usize], u64, usize) -> Result<(DeviceUpdateLoss, A), String> + Send,
    {
        if self.poisoned {
            return Err(TchTrainingError::Invalid(
                "trainer must restore a checkpoint after a failed optimizer update",
            ));
        }
        let ranks = replicas.len() + 1;
        if attempts == 0
            || attempts > i64::MAX as u64
            || !(2..=8).contains(&ranks)
            || batch_size < ranks
        {
            return Err(TchTrainingError::Invalid(
                "invalid data-parallel update interval",
            ));
        }
        let mut devices = vec![variables.device()];
        for (_, replica) in replicas.iter() {
            let device = replica.device();
            if !matches!(device, Device::Cuda(_)) || devices.contains(&device) {
                return Err(TchTrainingError::Invalid(
                    "replica devices must be distinct CUDA devices",
                ));
            }
            devices.push(device);
        }
        if !matches!(variables.device(), Device::Cuda(_)) || model.device() != variables.device() {
            return Err(TchTrainingError::Invalid(
                "master model and variables must use the same CUDA device",
            ));
        }
        let start_attempt = self.progress.attempted;
        let attempted = start_attempt
            .checked_add(attempts)
            .ok_or(TchTrainingError::Invalid(
                "training attempt counter overflow",
            ))?;
        let mut flat = tch::no_grad(|| FlatAdamW::new(&self.optimizer, model))?;
        let mut replica_parameters = replicas
            .iter()
            .map(|(_, replica)| bind_replica_parameters(&self.optimizer, variables, replica))
            .collect::<Result<Vec<_>, _>>()?;
        let mut weight_buffers: Vec<_> = devices[1..]
            .iter()
            .map(|&device| Tensor::empty(flat.weights().size(), (Kind::Float, device)))
            .collect();
        self.poisoned = true;
        sync_replicas(flat.weights(), &mut weight_buffers, &mut replica_parameters)?;
        let primary_parameters: Vec<_> = self
            .optimizer
            .parameter_refs()
            .into_iter()
            .map(Tensor::shallow_clone)
            .collect();
        let groups = flat.group_count();
        let mut sampler = self.sampler.clone();

        let result = std::thread::scope(|scope| {
            let mut workers = Vec::with_capacity(ranks - 1);
            let mut joins = Vec::with_capacity(ranks - 1);
            for ((objective, _), parameters) in replicas.iter_mut().zip(&replica_parameters) {
                let parameters: Vec<_> = parameters.iter().map(Tensor::shallow_clone).collect();
                let (send_work, receive_work) = sync_channel::<RankBatch>(1);
                let (send_result, receive_result) = sync_channel(1);
                let join = scope.spawn(move || {
                    for batch in receive_work {
                        let result = compute_rank(&parameters, groups, batch, objective);
                        if send_result.send(result).is_err() {
                            break;
                        }
                    }
                });
                joins.push(join);
                workers.push((send_work, receive_result));
            }

            let result = (|| {
                let mut journal = Vec::new();
                for attempt in start_attempt..attempted {
                    let indices =
                        crate::stage_profile::measure("sampler", || sampler.next(batch_size))?;
                    let mut shards = partition_batch(&indices, ranks, sequential).into_iter();
                    let outputs = crate::stage_profile::measure("rank_forward_backward", || {
                        let primary_work = shards.next().expect("primary shard");
                        for ((send, _), work) in workers.iter().zip(shards) {
                            dispatch(
                                send,
                                RankBatch {
                                    work,
                                    attempt,
                                    batch_size,
                                },
                            )?;
                        }
                        let mut outputs = vec![compute_rank(
                            &primary_parameters,
                            groups,
                            RankBatch {
                                work: primary_work,
                                attempt,
                                batch_size,
                            },
                            &mut primary_objective,
                        )?];
                        for (_, receive) in &workers {
                            outputs.push(receive.recv().map_err(|_| worker_lost())??);
                        }
                        Ok::<_, TchTrainingError>(outputs)
                    })?;
                    let mut gradients = Vec::with_capacity(ranks);
                    let mut defined = vec![false; primary_parameters.len()];
                    let mut losses = Vec::with_capacity(ranks);
                    let mut votes = Vec::with_capacity(ranks);
                    let mut group_votes = Vec::with_capacity(ranks);
                    let mut audits = Vec::new();
                    for output in outputs {
                        gradients.push(output.gradient);
                        for (total, local) in defined.iter_mut().zip(output.defined) {
                            *total |= local;
                        }
                        losses.push(output.data.loss.to_device(variables.device()));
                        votes.push(output.data.valid.to_device(variables.device()));
                        group_votes.push(output.data.group_activity.to_device(variables.device()));
                        audits.extend(output.audits);
                    }
                    crate::stage_profile::measure("gradient_reduce", || {
                        reduce_gradients(&mut gradients)
                    })?;
                    let loss = Tensor::stack(&losses, 0).sum(Kind::Float);
                    let update = DeviceUpdateLoss {
                        valid: Tensor::stack(&votes, 0).all().logical_and(&loss.isfinite()),
                        group_activity: Tensor::stack(&group_votes, 0).any_dim(0, false),
                        loss,
                    };
                    crate::stage_profile::measure("adamw", || {
                        tch::no_grad(|| {
                            flat.update_flat(&mut self.optimizer, &update, &gradients[0], &defined)
                        })
                    })?;
                    sync_replicas(flat.weights(), &mut weight_buffers, &mut replica_parameters)?;
                    audits.sort_unstable_by_key(|(position, _)| *position);
                    journal.extend(audits.into_iter().map(|(_, audit)| audit));
                }
                Ok(journal)
            })();
            // On error every worker can finish its last job without a receiver.
            // Close all channels and join before touching rollback state.
            drop(workers);
            let mut panicked = false;
            for join in joins {
                panicked |= join.join().is_err();
            }
            if panicked {
                Err(worker_lost())
            } else {
                result
            }
        })
        .and_then(|journal| {
            crate::stage_profile::measure("interval_audit_commit", || {
                flat.finish(&mut self.optimizer, || commit_audit(&journal))
            })
        });

        match result {
            Ok((accepted, last)) => {
                self.progress.attempted = attempted;
                self.progress.accepted += accepted;
                self.progress.rejected += attempts - accepted;
                self.sampler = sampler;
                self.poisoned = false;
                Ok(last)
            }
            Err(error) => {
                tch::no_grad(|| flat.rollback(&mut self.optimizer))?;
                // Replicas will be initialized from the restored master when
                // the next interval starts. Never reenter a failed collective.
                self.poisoned = matches!(
                    error,
                    TchTrainingError::Invalid(crate::nn_training::optimizer::NONFINITE_CANDIDATE)
                        | TchTrainingError::Torch(_)
                );
                Err(error)
            }
        }
    }
}

fn worker_lost() -> TchTrainingError {
    TchTrainingError::Torch(tch::TchError::Torch("CUDA training worker stopped".into()))
}

fn dispatch(sender: &SyncSender<RankBatch>, batch: RankBatch) -> Result<(), TchTrainingError> {
    sender.send(batch).map_err(|_| worker_lost())
}

fn sync_replicas(
    weights: &Tensor,
    buffers: &mut [Tensor],
    parameters: &mut [Vec<Tensor>],
) -> Result<(), TchTrainingError> {
    crate::stage_profile::measure("replica_sync", || {
        tch::no_grad(|| {
            if buffers.len() == 1 {
                buffers[0].f_copy_(weights)?;
            } else {
                let tensors: Vec<_> = std::iter::once(weights.shallow_clone())
                    .chain(buffers.iter().map(Tensor::shallow_clone))
                    .collect();
                collective(&tensors, false)?;
            }
            for (buffer, parameters) in buffers.iter().zip(parameters) {
                let mut start = 0;
                for parameter in parameters {
                    let size = parameter.numel() as i64;
                    parameter.f_copy_(
                        &buffer
                            .narrow(0, start, size)
                            .view(parameter.size().as_slice()),
                    )?;
                    start += size;
                }
            }
            Ok(())
        })
    })
}

fn reduce_gradients(gradients: &mut [Tensor]) -> Result<(), TchTrainingError> {
    if gradients.len() == 2 {
        let replica = gradients[1].to_device(gradients[0].device());
        let _ = gradients[0].f_add_(&replica)?;
        return Ok(());
    }
    collective(gradients, true)
}

#[cfg(target_os = "linux")]
fn collective(tensors: &[Tensor], reduce: bool) -> Result<(), TchTrainingError> {
    crate::cuda::training_collective(tensors, reduce)?;
    Ok(())
}

#[cfg(not(target_os = "linux"))]
fn collective(_: &[Tensor], _: bool) -> Result<(), TchTrainingError> {
    Err(TchTrainingError::Invalid(
        "more than two training devices require Linux with NCCL",
    ))
}

fn compute_rank<A>(
    parameters: &[Tensor],
    group_count: i64,
    batch: RankBatch,
    objective: &mut impl FnMut(&[usize], u64, usize) -> Result<(DeviceUpdateLoss, A), String>,
) -> Result<RankResult<A>, TchTrainingError> {
    let device = parameters
        .first()
        .ok_or(TchTrainingError::Invalid("empty training rank"))?
        .device();
    let Device::Cuda(index) = device else {
        return Err(TchTrainingError::Invalid("training rank must use CUDA"));
    };
    let _device_guard =
        crate::cuda::DeviceGuard::enter(index).map_err(TchTrainingError::Objective)?;
    let refs: Vec<_> = parameters.iter().collect();
    let mut accumulated: Vec<Option<Tensor>> = (0..parameters.len()).map(|_| None).collect();
    let mut losses = Vec::with_capacity(batch.work.len());
    let mut votes = Vec::with_capacity(batch.work.len());
    let mut groups = Vec::with_capacity(batch.work.len());
    let mut audits = Vec::with_capacity(batch.work.len());
    for (position, indices) in batch.work {
        let (data, audit) = crate::stage_profile::measure("bellman_and_loss", || {
            objective(&indices, batch.attempt, position)
        })
        .map_err(TchTrainingError::Objective)?;
        if data.loss.device() != device
            || data.loss.kind() != Kind::Float
            || data.loss.numel() != 1
            || !data.loss.requires_grad()
            || data.valid.device() != device
            || data.valid.kind() != Kind::Bool
            || data.valid.dim() != 0
            || data.group_activity.device() != device
            || data.group_activity.kind() != Kind::Bool
            || data.group_activity.size() != [group_count]
        {
            return Err(TchTrainingError::Invalid(
                "training rank objective tensor contract differs",
            ));
        }
        let scaled = &data.loss * (indices.len() as f64 / batch.batch_size as f64);
        let gradients = crate::stage_profile::measure("backward", || {
            Tensor::f_run_backward(&[&scaled], &refs, false, false)
        })?;
        if gradients.len() != parameters.len() {
            return Err(TchTrainingError::Invalid(
                "autograd gradient count differs from parameter count",
            ));
        }
        tch::no_grad(|| -> Result<(), TchTrainingError> {
            for ((sum, gradient), parameter) in
                accumulated.iter_mut().zip(gradients).zip(parameters)
            {
                if gradient.defined() {
                    if gradient.is_sparse()
                        || gradient.kind() != Kind::Float
                        || gradient.device() != device
                        || gradient.size() != parameter.size()
                    {
                        return Err(TchTrainingError::Invalid(
                            "training rank gradient tensor contract differs",
                        ));
                    }
                    *sum = Some(match sum.take() {
                        Some(previous) => previous + gradient,
                        None => gradient,
                    });
                }
            }
            Ok(())
        })?;
        losses.push(scaled.detach().view([]));
        votes.push(data.valid);
        groups.push(data.group_activity);
        audits.push((position, audit));
    }
    let (gradient, defined) = flatten_gradients(&accumulated, parameters);
    let data = DeviceUpdateLoss {
        loss: Tensor::stack(&losses, 0).sum(Kind::Float),
        valid: Tensor::stack(&votes, 0).all(),
        group_activity: Tensor::stack(&groups, 0).any_dim(0, false),
    };
    Ok(RankResult {
        gradient,
        defined,
        data,
        audits,
    })
}

fn bind_replica_parameters(
    optimizer: &super::super::super::optimizer::AdamW,
    master: &VarStore,
    replica: &VarStore,
) -> Result<Vec<Tensor>, TchTrainingError> {
    let names = optimizer.parameter_names();
    let refs = optimizer.parameter_refs();
    if names.len() != refs.len() {
        return Err(TchTrainingError::Invalid(
            "optimizer parameter identity mismatch",
        ));
    }
    let master_values = master.variables();
    let replica_values = replica.variables();
    let mut parameters = Vec::with_capacity(names.len());
    for (name, parameter) in names.iter().zip(refs) {
        let source = master_values.get(name).ok_or(TchTrainingError::Invalid(
            "master parameter name is missing",
        ))?;
        let target = replica_values.get(name).ok_or(TchTrainingError::Invalid(
            "replica parameter name is missing",
        ))?;
        if source.data_ptr() != parameter.data_ptr()
            || source.kind() != Kind::Float
            || target.kind() != Kind::Float
            || source.size() != target.size()
            || source.device() != master.device()
            || target.device() != replica.device()
            || !target.requires_grad()
        {
            return Err(TchTrainingError::Invalid(
                "replica parameter contract differs",
            ));
        }
        parameters.push(target.shallow_clone());
    }
    Ok(parameters)
}

fn flatten_gradients(gradients: &[Option<Tensor>], parameters: &[Tensor]) -> (Tensor, Vec<bool>) {
    let mut parts = Vec::with_capacity(parameters.len());
    let mut defined = Vec::with_capacity(parameters.len());
    for (gradient, parameter) in gradients.iter().zip(parameters) {
        match gradient {
            Some(gradient) => {
                parts.push(gradient.reshape([-1]));
                defined.push(true);
            }
            None => {
                parts.push(Tensor::zeros_like(parameter).reshape([-1]));
                defined.push(false);
            }
        }
    }
    (Tensor::cat(&parts, 0), defined)
}
