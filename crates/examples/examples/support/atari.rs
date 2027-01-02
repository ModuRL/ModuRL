use burn::tensor::{DType, Device, Int, Tensor};
use modurl::{observation_batch::ObservationBatch, prelude::*};
use modurl_ale::{
    AtariGym, AtariInfo, RgbScreen,
    wrappers::{EpisodicLifeGym, FireResetGym, FireResetGymError, NoopResetGym, WarpGym},
};
#[cfg(feature = "rendering")]
use modurl_ale::{CaptureEpisodeGym, EpisodeCaptureHandle, LiveRenderGym};
use std::path::PathBuf;

/// Four CPU U8 frames per observation, with batches [batch_size, 4, 84, 84].
#[derive(Clone, Debug)]
pub struct FrameObservationSpace;

impl ObservationSpace for FrameObservationSpace {
    type Batch = Tensor<4, Int>;

    /// Checks native U8 observations [batch_size, 4, 84, 84] without changing kind or axes.
    fn contains(&self, observations: &Tensor<4, Int>) -> bool {
        observations.dims()[1..] == [4, 84, 84] && observations.dtype() == DType::U8
    }

    fn shape(&self) -> Shape {
        Shape::Leaf(vec![4, 84, 84])
    }
}

enum OptionalFireResetGym<G> {
    Plain(G),
    Fire(FireResetGym<G>),
}

impl<G, I> Gym<I, 2> for OptionalFireResetGym<G>
where
    G: Gym<I, 2, ActionSpace = Discrete>,
{
    type Error = FireResetGymError<G::Error>;
    type ActionSpace = Discrete;
    type ObservationSpace = G::ObservationSpace;

    /// Resets native observations with the wrapped item shape and kind; FIRE games receive startup actions.
    fn reset(
        &mut self,
    ) -> Result<
        ResetInfo<I, <<G::ObservationSpace as ObservationSpace>::Batch as ObservationBatch>::Item>,
        Self::Error,
    > {
        match self {
            Self::Plain(gym) => gym.reset().map_err(FireResetGymError::GymError),
            Self::Fire(gym) => gym.reset(),
        }
    }

    /// Forwards Int actions [1] and preserves the wrapped observation item shape, dtype, and kind.
    fn step(
        &mut self,
        action: Tensor<1, Int>,
    ) -> Result<
        StepInfo<I, <<G::ObservationSpace as ObservationSpace>::Batch as ObservationBatch>::Item>,
        Self::Error,
    > {
        match self {
            Self::Plain(gym) => gym.step(action).map_err(FireResetGymError::GymError),
            Self::Fire(gym) => gym.step(action),
        }
    }

    fn action_space(&self) -> Discrete {
        match self {
            Self::Plain(gym) => gym.action_space(),
            Self::Fire(gym) => gym.action_space(),
        }
    }

    fn observation_space(&self) -> Self::ObservationSpace {
        match self {
            Self::Plain(gym) => gym.observation_space(),
            Self::Fire(gym) => gym.observation_space(),
        }
    }
}

type BaseAtariGym =
    MaxAndSkipGym<NoopResetGym<RecordEpisodeStatisticsGym<TimeLimitGym<AtariGym<RgbScreen>>>>>;

fn make_base_atari_env(
    rom_path: PathBuf,
    seed: i32,
    max_episode_frames: usize,
) -> (BaseAtariGym, bool) {
    let mut env = AtariGym::<RgbScreen>::builder()
        .rom_path(rom_path)
        .random_seed(seed)
        .repeat_action_probability(0.0)
        .build()
        .expect("failed to load the Atari ROM");
    let has_fire = env.minimal_action_set().contains(&1);
    let env = TimeLimitGym::new(env, max_episode_frames).unwrap();
    let env = RecordEpisodeStatisticsGym::new(env);
    let env = NoopResetGym::new_with_noop_max(env, 30);
    let env = MaxAndSkipGym::new(env, 4).unwrap();
    (env, has_fire)
}

fn finish_atari_stack<G>(
    env: G,
    has_fire: bool,
) -> impl Gym<
    RawRewardInfo<EpisodeStatisticsInfo<AtariInfo>>,
    2,
    ActionSpace = Discrete,
    ObservationSpace = FrameObservationSpace,
    Error: Send + Sync + std::fmt::Debug,
> + Send
where
    G: Gym<EpisodeStatisticsInfo<AtariInfo>, 2, ActionSpace = Discrete> + Send,
    G::ObservationSpace: ObservationSpace<Batch = Tensor<4, Int>> + Send,
    G::Error: Send + Sync + std::fmt::Debug,
{
    let env = EpisodicLifeGym::new(env, &Device::flex());
    let env = if has_fire {
        OptionalFireResetGym::Fire(FireResetGym::new(env))
    } else {
        OptionalFireResetGym::Plain(env)
    };
    let env = RecordRawRewardGym::new(env);
    let env = ClipRewardGym::new(env);
    let env = WarpGym::new(env);
    FrameStackGym::new(env, 4, FrameObservationSpace).unwrap()
}

/// Builds the standard Atari preprocessing stack on CPU with native U8 observations [4, 84, 84].
/// The time limit counts emulator frames. Actions are CPU Int [1]; raw metrics cover complete games.
#[allow(dead_code)]
pub fn make_atari_env(
    rom_path: PathBuf,
    seed: i32,
    max_episode_frames: usize,
) -> impl Gym<
    RawRewardInfo<EpisodeStatisticsInfo<AtariInfo>>,
    2,
    ActionSpace = Discrete,
    ObservationSpace = FrameObservationSpace,
    Error: Send + Sync + std::fmt::Debug,
> + Send {
    let (env, has_fire) = make_base_atari_env(rom_path, seed, max_episode_frames);
    finish_atari_stack(env, has_fire)
}

/// Builds the standard Atari preprocessing stack with demand-driven full-resolution RGB episode capture.
#[cfg(feature = "rendering")]
#[allow(dead_code)]
pub fn make_captured_atari_env(
    rom_path: PathBuf,
    seed: i32,
    max_episode_frames: usize,
    capture: EpisodeCaptureHandle,
) -> impl Gym<
    RawRewardInfo<EpisodeStatisticsInfo<AtariInfo>>,
    2,
    ActionSpace = Discrete,
    ObservationSpace = FrameObservationSpace,
    Error: Send + Sync + std::fmt::Debug,
> + Send {
    let (env, has_fire) = make_base_atari_env(rom_path, seed, max_episode_frames);
    finish_atari_stack(CaptureEpisodeGym::new(env, capture), has_fire)
}

/// Builds the standard Atari preprocessing stack with live full-resolution RGB window rendering.
#[cfg(feature = "rendering")]
#[allow(dead_code)]
pub fn make_live_rendered_atari_env(
    rom_path: PathBuf,
    seed: i32,
    max_episode_frames: usize,
) -> impl Gym<
    RawRewardInfo<EpisodeStatisticsInfo<AtariInfo>>,
    2,
    ActionSpace = Discrete,
    ObservationSpace = FrameObservationSpace,
    Error: std::fmt::Debug,
> {
    let (env, has_fire) = make_base_atari_env(rom_path, seed, max_episode_frames);
    let env = LiveRenderGym::new(env, "Atari Play", 160, 210)
        .expect("failed to create Atari render window");
    let env = EpisodicLifeGym::new(env, &Device::flex());
    let env = if has_fire {
        OptionalFireResetGym::Fire(FireResetGym::new(env))
    } else {
        OptionalFireResetGym::Plain(env)
    };
    let env = RecordRawRewardGym::new(env);
    let env = ClipRewardGym::new(env);
    let env = WarpGym::new(env);
    FrameStackGym::new(env, 4, FrameObservationSpace).unwrap()
}
