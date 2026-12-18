use burn::{
    module::Module,
    nn::{Initializer, Relu, conv::Conv2d},
    tensor::{DType, Device, Int, Tensor, activation::leaky_relu},
};
use modurl::models::{Forward, MLP, ModelError};

use crate::support::nature_cnn::convolution;

#[derive(Module, Debug)]
pub(crate) struct Network {
    conv1: Conv2d,
    conv2: Conv2d,
    conv3: Conv2d,
    features: MLP,
}

impl Network {
    pub(crate) fn new(device: &Device, predictor: bool) -> Result<Self, ModelError> {
        Ok(Self {
            conv1: convolution([1, 32], 8, 4, device, true),
            conv2: convolution([32, 64], 4, 2, device, true),
            conv3: convolution([64, 64], 3, 1, device, true),
            features: MLP::builder()
                .input_size(64 * 7 * 7)
                .output_size(512)
                .hidden_layer_sizes(if predictor { vec![512, 512] } else { vec![] })
                .activation(Relu)
                .hidden_initializer(Initializer::Orthogonal {
                    gain: 2.0f64.sqrt(),
                })
                .output_initializer(Initializer::Orthogonal {
                    gain: 2.0f64.sqrt(),
                })
                .options((device, DType::F32))
                .build()?,
        })
    }
}

impl Forward<Tensor<4, Int>> for Network {
    type Output = Tensor<2>;
    type Error = ModelError;

    /// Encodes the latest frame from observations shaped `[batch, stack, 84, 84]` as `[batch, 512]` features.
    fn forward(&self, observations: Tensor<4, Int>) -> Result<Tensor<2>, ModelError> {
        let [batch, channels, height, width] = observations.dims();
        let latest = observations.slice([0..batch, channels - 1..channels, 0..height, 0..width]);
        let pixels = latest.float().cast(DType::F32) / 255.0;
        let features = leaky_relu(self.conv1.forward(pixels), 0.01);
        let features = leaky_relu(self.conv2.forward(features), 0.01);
        let features = leaky_relu(self.conv3.forward(features), 0.01);
        self.features.forward(features.reshape([batch, 64 * 7 * 7]))
    }
}
