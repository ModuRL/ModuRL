//! Common imports for building ModuRL training programs.
//!
//! This prelude re-exports the traits users need for method resolution and the
//! high-use ModuRL types that appear in most examples. External crates such as
//! the tensor framework and ModuRL Gym are intentionally left explicit.

pub use crate::advantage_estimation::{
    AdvantageEstimate, AdvantageEstimator, GAE, GAEError, NStep, NStepError, UPGO,
};
pub use crate::agents::{
    Agent, ToEnvironmentActions,
    a2c::{
        A2CAgent, A2CCollectionLogEntry, A2CConfigurationError, A2CEpisodeLogEntry, A2CError,
        A2CLogEntry, A2CLogger,
    },
    action_value_critic::{
        ActionValueCriticAggregationMode, ActionValueCriticError, ActionValueCriticNetwork,
        DiscreteVectorHeadCritic, ScalarStateActionCritic,
    },
    deterministic_actor_critic::{
        DeterministicActorCriticCollectionLogEntry, DeterministicActorCriticConfigurationError,
        DeterministicActorCriticEpisodeLogEntry, DeterministicActorCriticError,
        DeterministicActorCriticLogEntry, DeterministicActorCriticModelGroup,
        DeterministicActorCriticModelTypes,
        ddpg::{DDPGAgent, DDPGLogger, DDPGModels},
        td3::{TD3Agent, TD3Logger, TD3Models},
    },
    online_target::{OnlineTarget, OnlineTargetError},
    ppo::{
        PPOAgent, PPOCollectionLogEntry, PPOConfigurationError, PPOEpisodeLogEntry, PPOError,
        PPOLogEntry, PPOLogger, PPOModelGroup, PPOModelTypes, PPONetwork, PPONetworkError,
        PolicySamples, SeparatePPOConfig, SeparatePPOModels, SharedPPOActModels, SharedPPOConfig,
        SharedPPOModels,
    },
    q_learning::{
        QAgentError, QCollectionLogEntry, QEpisodeLogEntry, QLearningConfigurationError,
        QLearningReplayError, QLogEntry, QModels, QNetwork,
        ddqn::{DDQNAgent, DDQNLogger},
        dqn::{DQNAgent, DQNLogger},
    },
    sac::{
        SACAgent, SACCollectionLogEntry, SACConfigurationError, SACEntropyConfiguration,
        SACEpisodeLogEntry, SACError, SACLogEntry, SACLogger, SACModelGroup, SACModelTypes,
        SACModels, SACPolicy, SACPolicyModel, SACReplayError,
    },
};
pub use crate::distributions::{
    AffineTransform, AffineTransformError, CategoricalDistribution, CategoricalDistributionError,
    DifferentiableExpectation, DistEval, Distribution, DistributionTensorError,
    DistributionTransform, ExpectationTerms, GaussianDistribution, GaussianDistributionError,
    TanhTransform, TransformedDistribution, TransformedDistributionError,
};
pub use crate::gym::{
    Gym, MultiGym, MultiGymStepInfo, ObservationItem, PerfectStateGym, PerfectStateMultiGym,
    ResetInfo, StackedMultiGym, StackedMultiGymError, StepInfo, VectorizedGymError,
    VectorizedGymWrapper,
};
#[cfg(feature = "multithreading")]
pub use crate::gym::{
    MultithreadedStackedMultiGym, MultithreadedVectorizedGymWrapper,
    WorkStealingVectorizedGymWrapper,
};
pub use crate::models::{
    DuelingMLP, Forward, MLP, MaskedLogits, MaskedLogitsError, ModelError,
    probabilistic_model::ExpectationPolicy, probabilistic_model::PolicyTypes,
    probabilistic_model::ProbabilisticPolicy, probabilistic_model::ProbabilisticPolicyModel,
    probabilistic_model::ProbabilisticPolicyModelError,
};
pub use crate::multi_agent::MultiAgentGym;
pub use crate::objectives::{bellman_targets, clipped_value_loss};
pub use crate::observation_batch::{
    LegalActionMaskedObservation, ObservationBatch, ObservationBatchError,
};
pub use crate::parameter_schedule::{
    ConstantSchedule, ExponentialSchedule, LinearSchedule, ParameterSchedule, ScheduleProgress,
    ScheduleProgressError,
};
pub use crate::spaces::{
    ActionMap, ActionSpace, BoxSpace, Discrete, LegalActionMaskedObservationSpace,
    ObservationSpace, Shape, SpaceError,
};
pub use crate::tensor_rank::{NextRank, PrevRank, TensorBatchTypes};
pub use crate::wrappers::{
    BoundRndMultiGym, ClipRewardGym, ClipRewardGymError, DeviceMultiGymWrapper, EpisodeStatistics,
    EpisodeStatisticsInfo, FrameStackGym, FrameStackGymConfigurationError, FrameStackGymError,
    InputMapMultiGymWrapper, MaxAndSkipGym, MaxAndSkipGymConfigurationError, MaxAndSkipGymError,
    NormalizeObservationGym, NormalizeObservationGymConfigurationError,
    NormalizeObservationGymError, NormalizeObservationGymState, NormalizeRewardGym,
    NormalizeRewardGymConfigurationError, NormalizeRewardGymState, OutputMapMultiGymWrapper,
    RawRewardInfo, RecordEpisodeStatisticsGym, RecordRawRewardGym, RndModels,
    RndMultiGymConfigurationError, RndMultiGymError, RndMultiGymWrapper, RunningMeanStd,
    RunningMeanStdError, TensorMapMultiGymError, TimeLimitGym, TimeLimitGymConfigurationError,
};
pub use crate::{ClipGradientsError, clip_gradients};
