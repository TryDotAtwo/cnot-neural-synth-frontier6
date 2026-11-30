use super::artifacts::PinnedRunData;
use super::feature_runtime;
use crate::device_feature_plan::DeviceFeaturePlan;
use crate::model::FusionDistanceField;
use crate::objective::{DeviceTrainingReplica, FullGraphObjective};
use crate::run_config::manifest::{
    FeatureContextsSpec, FeaturePolicySpec, ModelSpec, ObjectiveSpec, TrainingSpec,
};
use crate::{FeatureRegistry, FrozenDataset};
use std::collections::{BTreeSet, HashMap};
use tch::{nn::VarStore, Device};

/// Reconstruct the physical providers, exact objective and model from the same
/// artifacts for training and for read-only checkpoint evaluation.
pub(super) struct BoundField {
    pub dataset: FrozenDataset,
    pub registry: FeatureRegistry,
    pub plans: HashMap<u32, DeviceFeaturePlan>,
    pub selected_count: usize,
    pub objective: FullGraphObjective,
    pub model: FusionDistanceField,
    pub variables: VarStore,
    pub replicas: Vec<BoundReplica>,
}

pub(super) struct BoundReplica {
    pub plans: HashMap<u32, DeviceFeaturePlan>,
    pub model: FusionDistanceField,
    pub variables: VarStore,
}

impl BoundReplica {
    pub(super) fn for_training(&mut self) -> DeviceTrainingReplica<'_> {
        DeviceTrainingReplica {
            model: &mut self.model,
            variables: &self.variables,
            plans: std::mem::take(&mut self.plans),
        }
    }
}

impl BoundField {
    pub(super) fn build(
        data: PinnedRunData,
        contexts: FeatureContextsSpec,
        policy_spec: FeaturePolicySpec,
        model: ModelSpec,
        objective: ObjectiveSpec,
        training: &TrainingSpec,
        widths: BTreeSet<u32>,
        replica_devices: &[usize],
    ) -> Result<Self, String> {
        let PinnedRunData {
            alphabets,
            catalogs,
            dataset,
        } = data;
        let feature_runtime::FeatureRuntime {
            registry,
            policy: master_policy,
            selected_count,
            plans,
        } = feature_runtime::build(
            contexts.clone(),
            policy_spec.clone(),
            &alphabets,
            training.seed,
            widths.clone(),
            training.cuda_device,
        )?;
        let replica_alphabets = alphabets.clone();
        let objective = FullGraphObjective::new(
            alphabets,
            &registry,
            master_policy.clone(),
            catalogs.into_values().collect(),
            dataset.forbidden_keys.iter().cloned().collect(),
            objective.build(),
        )
        .map_err(|e| format!("objective construction failed: {e}"))?;
        tch::manual_seed(training.seed as i64);
        let device = Device::Cuda(training.cuda_device);
        let variables = VarStore::new(device);
        let model_config = model.build();
        let model = FusionDistanceField::new_for_policy(
            &variables.root(),
            &registry,
            &master_policy,
            device,
            model_config.clone(),
        )
        .map_err(|e| e.to_string())?;
        let mut replicas = Vec::with_capacity(replica_devices.len());
        for &index in replica_devices {
            let runtime = feature_runtime::build(
                contexts.clone(),
                policy_spec.clone(),
                &replica_alphabets,
                training.seed,
                widths.clone(),
                index,
            )?;
            if runtime.selected_count != selected_count
                || runtime.registry.contract_sha256() != registry.contract_sha256()
                || runtime.policy.id().map_err(|e| e.to_string())?
                    != master_policy.id().map_err(|e| e.to_string())?
            {
                return Err("replica feature runtime differs from the master contract".into());
            }
            let device = Device::Cuda(index);
            let variables = VarStore::new(device);
            let model = FusionDistanceField::new_for_policy(
                &variables.root(),
                &runtime.registry,
                &runtime.policy,
                device,
                model_config.clone(),
            )
            .map_err(|e| e.to_string())?;
            replicas.push(BoundReplica { plans: runtime.plans, model, variables });
        }
        Ok(Self {
            registry,
            dataset,
            plans,
            selected_count,
            objective,
            model,
            variables,
            replicas,
        })
    }
}
