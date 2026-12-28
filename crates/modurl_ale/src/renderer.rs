use std::{
    mem,
    sync::{Arc, Mutex, PoisonError},
    time::{Duration, Instant},
};

use burn::tensor::{DType, Device, Int, Tensor, TensorReadError};
use minifb::{Window, WindowOptions};
use modurl::{
    gym::{Gym, MultiGym, MultiGymStepInfo, ResetInfo, StepInfo},
    spaces::ObservationSpace,
    tensor_rank::TensorBatchTypes,
};

#[derive(Debug, thiserror::Error)]
pub enum EpisodeRendererError {
    #[error("renderer dimensions must be nonzero, got {width}x{height}")]
    InvalidDimensions { width: usize, height: usize },
    #[error("renderer fps must be finite and positive, got {0}")]
    InvalidFps(f64),
    #[error("renderer window failed: {0}")]
    Window(#[from] minifb::Error),
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct Frame {
    width: usize,
    height: usize,
    pixels: Vec<u32>,
}

enum CaptureSlot {
    Idle,
    Capturing,
    Queued(Vec<Frame>),
}

struct CaptureState {
    slot: CaptureSlot,
    closed: bool,
}

impl CaptureState {
    fn new() -> Self {
        Self {
            slot: CaptureSlot::Idle,
            closed: false,
        }
    }
}

/// Thread-safe handle shared across [`CaptureEpisodeGym`] wrappers to coordinate demand-driven
/// episode capture without blocking training.
#[derive(Clone)]
pub struct EpisodeCaptureHandle {
    state: Arc<Mutex<CaptureState>>,
}

impl EpisodeCaptureHandle {
    fn try_claim(&self) -> bool {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if state.closed {
            return false;
        }
        if matches!(state.slot, CaptureSlot::Idle) {
            state.slot = CaptureSlot::Capturing;
            true
        } else {
            false
        }
    }

    fn finish(&self, frames: Vec<Frame>) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if matches!(state.slot, CaptureSlot::Capturing) {
            state.slot = if !state.closed && !frames.is_empty() {
                CaptureSlot::Queued(frames)
            } else {
                CaptureSlot::Idle
            };
        }
    }

    fn cancel(&self) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if matches!(state.slot, CaptureSlot::Capturing) {
            state.slot = CaptureSlot::Idle;
        }
    }

    fn is_closed(&self) -> bool {
        self.state
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .closed
    }
}

/// Main-thread viewer that plays back complete episodes captured by [`CaptureEpisodeGym`].
///
/// Owns the `!Send` `minifb::Window` so it works on macOS, Linux, and Windows while individual
/// environments remain `Send` for work stealing.
pub struct EpisodeRenderer {
    // Field order matters: `window` must drop before `present_buffer` because minifb on macOS
    // retains the last buffer pointer for Metal redraws until the next update or window drop.
    window: Option<Window>,
    present_buffer: Vec<u32>,
    state: Arc<Mutex<CaptureState>>,
    frame_period: Duration,
    current_episode: Vec<Frame>,
    current_frame: usize,
    next_frame_at: Option<Instant>,
    next_window_update_at: Option<Instant>,
    #[cfg(test)]
    presented_frames: Vec<Frame>,
    #[cfg(test)]
    window_pumps: usize,
}

impl EpisodeRenderer {
    /// Creates a viewer window and its paired `Send + Clone` capture handle.
    pub fn new(
        title: &str,
        width: usize,
        height: usize,
        fps: f64,
    ) -> Result<(Self, EpisodeCaptureHandle), EpisodeRendererError> {
        validate_dimensions(width, height)?;
        let frame_period = validate_fps(fps)?;
        let mut window = Window::new(title, width, height, WindowOptions::default())?;
        // Disable minifb's default 250 Hz sleep limiter so polling never blocks training.
        window.set_target_fps(0);
        Ok(Self::from_window(Some(window), frame_period))
    }

    #[cfg(test)]
    fn new_headless(fps: f64) -> Result<(Self, EpisodeCaptureHandle), EpisodeRendererError> {
        let frame_period = validate_fps(fps)?;
        Ok(Self::from_window(None, frame_period))
    }

    fn from_window(window: Option<Window>, frame_period: Duration) -> (Self, EpisodeCaptureHandle) {
        let state = Arc::new(Mutex::new(CaptureState::new()));
        let handle = EpisodeCaptureHandle {
            state: Arc::clone(&state),
        };
        let renderer = Self {
            window,
            present_buffer: Vec::new(),
            state,
            frame_period,
            current_episode: Vec::new(),
            current_frame: 0,
            next_frame_at: None,
            next_window_update_at: None,
            #[cfg(test)]
            presented_frames: Vec::new(),
            #[cfg(test)]
            window_pumps: 0,
        };
        (renderer, handle)
    }

    /// Returns whether the viewer window is still open (or active in headless tests).
    pub fn is_open(&self) -> bool {
        self.window.as_ref().is_none_or(Window::is_open)
    }

    /// Advances playback based on elapsed wall time and pumps window events.
    pub fn poll(&mut self) -> Result<(), EpisodeRendererError> {
        self.poll_at(Instant::now())
    }

    fn poll_at(&mut self, now: Instant) -> Result<(), EpisodeRendererError> {
        if !self.is_open() {
            self.close_state();
            self.current_episode.clear();
            self.current_frame = 0;
            self.next_frame_at = None;
            return Ok(());
        }

        if self.current_episode.is_empty() {
            if let Some(episode) = self.take_queued() {
                self.current_episode = episode;
                self.current_frame = 0;
                self.next_frame_at = Some(now + self.frame_period);
                self.next_window_update_at = Some(now + self.frame_period);
                self.present_current_frame()?;
            } else {
                self.pump_window_if_due(now);
            }
            return Ok(());
        }

        if self.next_frame_at.is_some_and(|due| now >= due) {
            self.current_frame += 1;
            if self.current_frame >= self.current_episode.len() {
                if let Some(next_episode) = self.take_queued() {
                    self.current_episode = next_episode;
                    self.current_frame = 0;
                    self.next_frame_at = Some(now + self.frame_period);
                    self.next_window_update_at = Some(now + self.frame_period);
                    self.present_current_frame()?;
                } else {
                    self.current_episode.clear();
                    self.current_frame = 0;
                    self.next_frame_at = None;
                    self.pump_window_if_due(now);
                }
            } else {
                self.next_frame_at = Some(now + self.frame_period);
                self.next_window_update_at = Some(now + self.frame_period);
                self.present_current_frame()?;
            }
        } else {
            self.pump_window_if_due(now);
        }
        Ok(())
    }

    fn pump_window_if_due(&mut self, now: Instant) {
        if self.next_window_update_at.is_some_and(|due| now < due) {
            return;
        }
        self.next_window_update_at = Some(now + self.frame_period);
        if let Some(window) = &mut self.window {
            window.update();
        }
        #[cfg(test)]
        {
            self.window_pumps += 1;
        }
    }

    fn take_queued(&self) -> Option<Vec<Frame>> {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        if matches!(state.slot, CaptureSlot::Queued(_)) {
            match mem::replace(&mut state.slot, CaptureSlot::Idle) {
                CaptureSlot::Queued(frames) => Some(frames),
                CaptureSlot::Idle | CaptureSlot::Capturing => None,
            }
        } else {
            None
        }
    }

    fn close_state(&self) {
        let mut state = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        state.closed = true;
        if matches!(state.slot, CaptureSlot::Queued(_)) {
            state.slot = CaptureSlot::Idle;
        }
    }

    fn present_current_frame(&mut self) -> Result<(), EpisodeRendererError> {
        let frame = &self.current_episode[self.current_frame];
        self.present_buffer.resize(frame.pixels.len(), 0);
        self.present_buffer.copy_from_slice(&frame.pixels);
        if let Some(window) = &mut self.window {
            window.update_with_buffer(&self.present_buffer, frame.width, frame.height)?;
        }
        #[cfg(test)]
        self.presented_frames.push(frame.clone());
        Ok(())
    }
}

impl Drop for EpisodeRenderer {
    fn drop(&mut self) {
        self.close_state();
    }
}

#[derive(Debug, thiserror::Error)]
pub enum CaptureEpisodeGymError<E> {
    #[error("wrapped gym error: {0}")]
    GymError(#[source] E),
    #[error("reading RGB observation failed: {0}")]
    Tensor(#[from] TensorReadError),
    #[error("episode capture requires nonempty RGB [height, width, 3], got {0:?}")]
    Shape(Vec<usize>),
    #[error("episode capture requires U8 observations, got {0:?}")]
    DType(DType),
    #[error("episode capture observations must use CPU Flex")]
    Device,
}

/// Wraps an individual RGB `Gym` to buffer complete episodes on demand for an [`EpisodeRenderer`].
///
/// At most one environment captures at a time, and only when the renderer has no queued next
/// episode. Non-capturing episodes do zero frame reading or allocation, and `CaptureEpisodeGym<G>`
/// stays `Send` whenever `G: Send`.
pub struct CaptureEpisodeGym<G> {
    gym: G,
    handle: EpisodeCaptureHandle,
    recording: bool,
    frames: Vec<Frame>,
}

impl<G> CaptureEpisodeGym<G> {
    pub fn new(gym: G, handle: EpisodeCaptureHandle) -> Self {
        Self {
            gym,
            handle,
            recording: false,
            frames: Vec::new(),
        }
    }

    /// Captures one CPU Flex U8 RGB observation `[height, width, 3]` when recording is active.
    fn record_observation<E>(
        &mut self,
        observation: &Tensor<3, Int>,
    ) -> Result<(), CaptureEpisodeGymError<E>> {
        if self.recording {
            self.frames.push(rgb_tensor_to_frame(observation)?);
        }
        Ok(())
    }
}

impl<G> Drop for CaptureEpisodeGym<G> {
    fn drop(&mut self) {
        if self.recording {
            self.handle.cancel();
        }
    }
}

impl<G, I, const BA: usize> Gym<I, BA> for CaptureEpisodeGym<G>
where
    G: Gym<I, BA>,
    G::ObservationSpace: ObservationSpace<Batch = Tensor<4, Int>>,
{
    type Error = CaptureEpisodeGymError<G::Error>;
    type ActionSpace = G::ActionSpace;
    type ObservationSpace = G::ObservationSpace;

    /// Resets the wrapped gym and claims episode capture if the renderer needs a next episode.
    /// Preserves the wrapped `[height, width, 3]` CPU U8 RGB observation unchanged.
    fn reset(&mut self) -> Result<ResetInfo<I, Tensor<3, Int>>, Self::Error> {
        let reset = self.gym.reset().map_err(CaptureEpisodeGymError::GymError)?;
        self.frames.clear();
        if self.recording {
            if self.handle.is_closed() {
                self.recording = false;
                self.handle.cancel();
            }
        } else {
            self.recording = self.handle.try_claim();
        }
        self.record_observation(&reset.observation)?;
        Ok(reset)
    }

    /// Forwards one unbatched action matching `ActionSpace` and preserves the wrapped `[height, width, 3]` CPU U8 RGB observation.
    /// Buffers frames only while this gym owns the capture slot and queues the episode on end.
    fn step(
        &mut self,
        action: <Self::ActionSpace as TensorBatchTypes>::Item,
    ) -> Result<StepInfo<I, Tensor<3, Int>>, Self::Error> {
        let step = self
            .gym
            .step(action)
            .map_err(CaptureEpisodeGymError::GymError)?;
        if self.recording {
            if self.handle.is_closed() {
                self.recording = false;
                self.frames.clear();
                self.handle.cancel();
                return Ok(step);
            }
            self.record_observation(&step.observation)?;
            if step.terminated || step.truncated {
                let episode = mem::take(&mut self.frames);
                self.recording = false;
                self.handle.finish(episode);
            }
        }
        Ok(step)
    }

    fn action_space(&self) -> Self::ActionSpace {
        self.gym.action_space()
    }

    fn observation_space(&self) -> Self::ObservationSpace {
        self.gym.observation_space()
    }
}

#[derive(Debug, thiserror::Error)]
pub enum EpisodeViewerMultiGymError<E> {
    #[error("wrapped multi-gym error: {0}")]
    GymError(#[source] E),
    #[error(transparent)]
    Renderer(#[from] EpisodeRendererError),
}

/// Main-thread `MultiGym` wrapper that ticks an [`EpisodeRenderer`] on every `reset()` and `step()`.
pub struct EpisodeViewerMultiGym<M> {
    gym: M,
    renderer: EpisodeRenderer,
}

impl<M> EpisodeViewerMultiGym<M> {
    pub fn new(gym: M, renderer: EpisodeRenderer) -> Self {
        Self { gym, renderer }
    }

    pub fn renderer(&self) -> &EpisodeRenderer {
        &self.renderer
    }

    pub fn renderer_mut(&mut self) -> &mut EpisodeRenderer {
        &mut self.renderer
    }
}

impl<M, I, const BA: usize> MultiGym<I, BA> for EpisodeViewerMultiGym<M>
where
    M: MultiGym<I, BA>,
{
    type Error = EpisodeViewerMultiGymError<M::Error>;
    type ActionSpace = M::ActionSpace;
    type ObservationSpace = M::ObservationSpace;

    /// Forwards batched actions `[num_envs, ...action_shape]` and ticks episode playback on the main thread.
    fn step(
        &mut self,
        action: <Self::ActionSpace as TensorBatchTypes>::Batch,
    ) -> Result<MultiGymStepInfo<I, <Self::ObservationSpace as ObservationSpace>::Batch>, Self::Error>
    {
        let step = self
            .gym
            .step(action)
            .map_err(EpisodeViewerMultiGymError::GymError)?;
        self.renderer.poll()?;
        Ok(step)
    }

    fn action_space(&self) -> Self::ActionSpace {
        self.gym.action_space()
    }

    fn observation_space(&self) -> Self::ObservationSpace {
        self.gym.observation_space()
    }

    fn num_envs(&self) -> usize {
        self.gym.num_envs()
    }

    /// Resets all wrapped slots, preserving the observation batch shape, and ticks episode playback.
    fn reset(
        &mut self,
    ) -> Result<<Self::ObservationSpace as ObservationSpace>::Batch, Self::Error> {
        let observations = self
            .gym
            .reset()
            .map_err(EpisodeViewerMultiGymError::GymError)?;
        self.renderer.poll()?;
        Ok(observations)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum LiveRenderGymError<E> {
    #[error("wrapped gym error: {0}")]
    GymError(#[source] E),
    #[error("reading RGB observation failed: {0}")]
    Tensor(#[from] TensorReadError),
    #[error("live rendering requires nonempty RGB [height, width, 3], got {0:?}")]
    Shape(Vec<usize>),
    #[error("live rendering requires U8 observations, got {0:?}")]
    DType(DType),
    #[error("live rendering observations must use CPU Flex")]
    Device,
    #[error("renderer window failed: {0}")]
    Window(#[from] minifb::Error),
}

/// Renders each `[height, width, 3]` CPU U8 observation live to a `minifb` window for single-gym playback.
pub struct LiveRenderGym<G> {
    gym: G,
    // Field order matters: `window` must drop before `present_buffer` because minifb on macOS
    // retains the last buffer pointer for Metal redraws until the next update or window drop.
    window: Window,
    present_buffer: Vec<u32>,
}

impl<G> LiveRenderGym<G> {
    pub fn new(
        gym: G,
        title: &str,
        width: usize,
        height: usize,
    ) -> Result<Self, EpisodeRendererError> {
        validate_dimensions(width, height)?;
        let mut window = Window::new(title, width, height, WindowOptions::default())?;
        window.set_target_fps(0);
        Ok(Self {
            gym,
            window,
            present_buffer: vec![0; width * height],
        })
    }

    /// Presents one CPU Flex U8 RGB observation `[height, width, 3]` to the window.
    fn present<E>(&mut self, observation: &Tensor<3, Int>) -> Result<(), LiveRenderGymError<E>> {
        if !self.window.is_open() {
            return Ok(());
        }
        let frame =
            rgb_tensor_to_frame::<std::convert::Infallible>(observation).map_err(|error| {
                match error {
                    CaptureEpisodeGymError::GymError(never) => match never {},
                    CaptureEpisodeGymError::Tensor(error) => LiveRenderGymError::Tensor(error),
                    CaptureEpisodeGymError::Shape(shape) => LiveRenderGymError::Shape(shape),
                    CaptureEpisodeGymError::DType(dtype) => LiveRenderGymError::DType(dtype),
                    CaptureEpisodeGymError::Device => LiveRenderGymError::Device,
                }
            })?;
        self.present_buffer.resize(frame.pixels.len(), 0);
        self.present_buffer.copy_from_slice(&frame.pixels);
        self.window
            .update_with_buffer(&self.present_buffer, frame.width, frame.height)?;
        Ok(())
    }
}

impl<G, I, const BA: usize> Gym<I, BA> for LiveRenderGym<G>
where
    G: Gym<I, BA>,
    G::ObservationSpace: ObservationSpace<Batch = Tensor<4, Int>>,
{
    type Error = LiveRenderGymError<G::Error>;
    type ActionSpace = G::ActionSpace;
    type ObservationSpace = G::ObservationSpace;

    /// Resets the wrapped gym and presents the `[height, width, 3]` CPU U8 RGB reset frame.
    fn reset(&mut self) -> Result<ResetInfo<I, Tensor<3, Int>>, Self::Error> {
        let reset = self.gym.reset().map_err(LiveRenderGymError::GymError)?;
        self.present(&reset.observation)?;
        Ok(reset)
    }

    /// Forwards one unbatched action matching `ActionSpace` and presents the `[height, width, 3]` CPU U8 RGB frame.
    fn step(
        &mut self,
        action: <Self::ActionSpace as TensorBatchTypes>::Item,
    ) -> Result<StepInfo<I, Tensor<3, Int>>, Self::Error> {
        let step = self
            .gym
            .step(action)
            .map_err(LiveRenderGymError::GymError)?;
        self.present(&step.observation)?;
        Ok(step)
    }

    fn action_space(&self) -> Self::ActionSpace {
        self.gym.action_space()
    }

    fn observation_space(&self) -> Self::ObservationSpace {
        self.gym.observation_space()
    }
}

fn validate_dimensions(width: usize, height: usize) -> Result<(), EpisodeRendererError> {
    if width == 0 || height == 0 {
        return Err(EpisodeRendererError::InvalidDimensions { width, height });
    }
    Ok(())
}

fn validate_fps(fps: f64) -> Result<Duration, EpisodeRendererError> {
    if !fps.is_finite() || fps <= 0.0 {
        return Err(EpisodeRendererError::InvalidFps(fps));
    }
    Ok(Duration::from_secs_f64(1.0 / fps))
}

/// Converts one CPU Flex U8 RGB tensor `[height, width, 3]` into a packed `0x00RRGGBB` frame.
fn rgb_tensor_to_frame<E>(
    observation: &Tensor<3, Int>,
) -> Result<Frame, CaptureEpisodeGymError<E>> {
    let dims = observation.dims();
    if dims[0] == 0 || dims[1] == 0 || dims[2] != 3 {
        return Err(CaptureEpisodeGymError::Shape(dims.to_vec()));
    }
    if observation.device() != Device::flex() {
        return Err(CaptureEpisodeGymError::Device);
    }
    let dtype = observation.dtype();
    if dtype != DType::U8 {
        return Err(CaptureEpisodeGymError::DType(dtype));
    }
    let data = observation
        .clone()
        .try_into_data()
        .map_err(TensorReadError::from)?;
    let bytes = data.as_slice::<u8>().map_err(TensorReadError::from)?;
    let pixels = bytes
        .as_chunks::<3>()
        .0
        .iter()
        .map(|rgb| ((rgb[0] as u32) << 16) | ((rgb[1] as u32) << 8) | rgb[2] as u32)
        .collect();
    Ok(Frame {
        width: dims[1],
        height: dims[0],
        pixels,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use burn::tensor::TensorData;
    use modurl::{
        gym::VectorizedGymWrapper,
        spaces::{Discrete, Shape},
    };

    #[derive(Clone, Debug)]
    struct TestRgbSpace;

    impl ObservationSpace for TestRgbSpace {
        type Batch = Tensor<4, Int>;

        /// Checks CPU U8 RGB batches `[batch_size, 2, 2, 3]`.
        fn contains(&self, observations: &Tensor<4, Int>) -> bool {
            observations.dims()[1..] == [2, 2, 3]
                && observations.dtype() == DType::U8
                && observations.device() == Device::flex()
        }

        fn shape(&self) -> Shape {
            Shape::Leaf(vec![2, 2, 3])
        }
    }

    struct CountingRgbGym {
        env_id: u8,
        episode_len: usize,
        step_in_episode: usize,
    }

    impl CountingRgbGym {
        fn new(env_id: u8, episode_len: usize) -> Self {
            Self {
                env_id,
                episode_len,
                step_in_episode: 0,
            }
        }

        fn frame(&self, value: u8) -> Tensor<3, Int> {
            let bytes = [self.env_id, value, 0].repeat(4);
            Tensor::from_data(
                TensorData::new(bytes, [2, 2, 3]),
                (&Device::flex(), DType::U8),
            )
        }
    }

    impl Gym<(), 2> for CountingRgbGym {
        type Error = std::convert::Infallible;
        type ActionSpace = Discrete;
        type ObservationSpace = TestRgbSpace;

        fn reset(&mut self) -> Result<ResetInfo<(), Tensor<3, Int>>, Self::Error> {
            self.step_in_episode = 0;
            Ok(ResetInfo {
                observation: self.frame(0),
                info: (),
            })
        }

        /// Accepts scalar Int action `[1]` and returns a `[2, 2, 3]` CPU U8 RGB frame.
        fn step(
            &mut self,
            _action: Tensor<1, Int>,
        ) -> Result<StepInfo<(), Tensor<3, Int>>, Self::Error> {
            self.step_in_episode += 1;
            let terminated = self.step_in_episode >= self.episode_len;
            Ok(StepInfo {
                observation: self.frame(self.step_in_episode as u8),
                reward: 1.0,
                terminated,
                truncated: false,
                info: (),
            })
        }

        fn action_space(&self) -> Discrete {
            Discrete::new(2).unwrap()
        }

        fn observation_space(&self) -> TestRgbSpace {
            TestRgbSpace
        }
    }

    #[test]
    fn capture_wrapper_and_handle_are_send() {
        fn assert_send<T: Send>() {}
        assert_send::<EpisodeCaptureHandle>();
        assert_send::<CaptureEpisodeGym<CountingRgbGym>>();
    }

    #[test]
    fn only_one_env_captures_and_blocks_until_queued_episode_is_popped() {
        let (mut renderer, handle) = EpisodeRenderer::new_headless(10.0).unwrap();
        let mut env_a = CaptureEpisodeGym::new(CountingRgbGym::new(1, 2), handle.clone());
        let mut env_b = CaptureEpisodeGym::new(CountingRgbGym::new(2, 2), handle.clone());

        env_a.reset().unwrap();
        env_b.reset().unwrap();
        assert!(env_a.recording);
        assert!(!env_b.recording);

        let action = Tensor::from_data([0i32], &Device::flex());
        env_a.step(action.clone()).unwrap();
        env_b.step(action.clone()).unwrap();
        env_a.step(action.clone()).unwrap();
        assert!(!env_a.recording);

        // Next episode is now queued, so neither env should claim a new capture on reset.
        env_a.reset().unwrap();
        env_b.reset().unwrap();
        assert!(!env_a.recording);
        assert!(!env_b.recording);

        // Viewer pops the queued episode on poll, returning the slot to Idle.
        let t0 = Instant::now();
        renderer.poll_at(t0).unwrap();
        assert_eq!(renderer.presented_frames.len(), 1);
        assert_eq!(renderer.presented_frames[0].pixels[0], 0x0001_0000);

        // While playing episode 1 with no next episode queued, env_b can claim capture.
        env_b.reset().unwrap();
        assert!(env_b.recording);
        env_a.reset().unwrap();
        assert!(!env_a.recording);

        env_b.step(action.clone()).unwrap();
        env_b.step(action).unwrap();
        assert!(!env_b.recording);

        // Advance through episode 1's remaining two frames (values 1 and 2), then roll into episode 2.
        renderer.poll_at(t0 + Duration::from_millis(100)).unwrap();
        renderer.poll_at(t0 + Duration::from_millis(200)).unwrap();
        renderer.poll_at(t0 + Duration::from_millis(300)).unwrap();
        assert_eq!(renderer.presented_frames.len(), 4);
        assert_eq!(renderer.presented_frames[1].pixels[0], 0x0001_0100);
        assert_eq!(renderer.presented_frames[2].pixels[0], 0x0001_0200);
        assert_eq!(renderer.presented_frames[3].pixels[0], 0x0002_0000);
    }

    fn claim_and_release(handle: EpisodeCaptureHandle) {
        let mut env_a = CaptureEpisodeGym::new(CountingRgbGym::new(1, 5), handle);
        env_a.reset().unwrap();
        assert!(env_a.recording);
    }

    #[test]
    fn dropping_capturing_gym_releases_capture_slot() {
        let (_renderer, handle) = EpisodeRenderer::new_headless(60.0).unwrap();
        claim_and_release(handle.clone());
        let mut env_b = CaptureEpisodeGym::new(CountingRgbGym::new(2, 5), handle);
        env_b.reset().unwrap();
        assert!(env_b.recording);
    }

    fn closed_handle() -> EpisodeCaptureHandle {
        let (_renderer, handle) = EpisodeRenderer::new_headless(60.0).unwrap();
        handle
    }

    #[test]
    fn dropping_renderer_closes_capture_handle() {
        let mut env = CaptureEpisodeGym::new(CountingRgbGym::new(1, 2), closed_handle());
        env.reset().unwrap();
        assert!(!env.recording);
    }

    #[test]
    fn closing_renderer_stops_active_capture_immediately() {
        let (renderer, handle) = EpisodeRenderer::new_headless(60.0).unwrap();
        let mut env = CaptureEpisodeGym::new(CountingRgbGym::new(1, 5), handle);
        env.reset().unwrap();
        assert!(env.recording);
        assert_eq!(env.frames.len(), 1);

        renderer.close_state();
        let action = Tensor::from_data([0i32], &Device::flex());
        env.step(action).unwrap();
        assert!(!env.recording);
        assert!(env.frames.is_empty());
    }

    #[test]
    fn present_buffer_survives_episode_end_and_idle_pumps_are_rate_limited() {
        let (mut renderer, handle) = EpisodeRenderer::new_headless(10.0).unwrap();
        let mut env = CaptureEpisodeGym::new(CountingRgbGym::new(3, 1), handle);
        env.reset().unwrap();
        env.step(Tensor::from_data([0i32], &Device::flex()))
            .unwrap();

        let t0 = Instant::now();
        renderer.poll_at(t0).unwrap();
        renderer.poll_at(t0 + Duration::from_millis(100)).unwrap();
        // Playback finishes with nothing queued; present_buffer keeps the last frame alive.
        renderer.poll_at(t0 + Duration::from_millis(200)).unwrap();
        assert!(renderer.current_episode.is_empty());
        assert_eq!(renderer.present_buffer, vec![0x0003_0100; 4]);
        assert_eq!(renderer.window_pumps, 1);

        // Rapid polls inside frame_period do not pump the window again.
        renderer.poll_at(t0 + Duration::from_millis(210)).unwrap();
        renderer.poll_at(t0 + Duration::from_millis(250)).unwrap();
        assert_eq!(renderer.window_pumps, 1);

        // Once frame_period elapses, window events are pumped once more.
        renderer.poll_at(t0 + Duration::from_millis(300)).unwrap();
        assert_eq!(renderer.window_pumps, 2);
    }

    #[test]
    fn viewer_multi_gym_ticks_renderer_on_steps() {
        let (renderer, handle) = EpisodeRenderer::new_headless(1000.0).unwrap();
        let envs = VectorizedGymWrapper::new(vec![
            CaptureEpisodeGym::new(CountingRgbGym::new(1, 2), handle.clone()),
            CaptureEpisodeGym::new(CountingRgbGym::new(2, 2), handle),
        ])
        .unwrap();
        let mut viewer_envs = EpisodeViewerMultiGym::new(envs, renderer);
        viewer_envs.reset().unwrap();
        let actions = Tensor::from_data([[0i32], [0i32]], &Device::flex());
        viewer_envs.step(actions.clone()).unwrap();
        viewer_envs.step(actions).unwrap();
        assert!(!viewer_envs.renderer().presented_frames.is_empty());
    }

    #[test]
    fn rejects_invalid_dimensions_and_fps() {
        assert!(matches!(
            EpisodeRenderer::new("test", 0, 210, 60.0),
            Err(EpisodeRendererError::InvalidDimensions {
                width: 0,
                height: 210
            })
        ));
        assert!(matches!(
            EpisodeRenderer::new_headless(0.0),
            Err(EpisodeRendererError::InvalidFps(_))
        ));
        assert!(matches!(
            EpisodeRenderer::new_headless(f64::NAN),
            Err(EpisodeRendererError::InvalidFps(_))
        ));
    }
}
