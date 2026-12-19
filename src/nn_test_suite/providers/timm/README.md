# timm model cases

Load a model with `load_case("timm/<model name>/model")`. The test suite runs
the whole model and the blocks listed in its row. Block paths are relative to
`case.module` and appear in the order returned by `case.submodule_keys`.

| Model name | Tested block paths | Paper |
| --- | --- | --- |
| `beit_base_patch16_224` | `blocks.0` | [BEiT][paper-beit] |
| `beitv2_base_patch16_224` | `blocks.0` | [BEiT v2][paper-beitv2] |
| `cait_xxs24_224` | `blocks.0`, `blocks_token_only.0` | [CaiT][paper-cait] |
| `coat_lite_tiny` | `serial_blocks2.0` | [CoaT][paper-coat] |
| `coatnet_0_rw_224` | `stages.2.blocks.0`, `stages.1.blocks.0`, `stages.2.blocks.1` | [CoAtNet][paper-coatnet] |
| `convnext_atto` | `stages.1.blocks.0`, `stages.1.downsample` | [ConvNeXt][paper-convnext] |
| `convnext_base` | `stages.1.blocks.0`, `stages.1.downsample` | [ConvNeXt][paper-convnext] |
| `convnext_large` | `stages.1.blocks.0`, `stages.1.downsample` | [ConvNeXt][paper-convnext] |
| `convnext_small` | `stages.1.blocks.0`, `stages.1.downsample` | [ConvNeXt][paper-convnext] |
| `convnext_tiny` | `stages.1.blocks.0`, `stages.1.downsample` | [ConvNeXt][paper-convnext] |
| `convnextv2_atto` | `stages.1.blocks.0`, `stages.1.downsample` | [ConvNeXt V2][paper-convnextv2] |
| `convnextv2_base` | `stages.1.blocks.0`, `stages.1.downsample` | [ConvNeXt V2][paper-convnextv2] |
| `convnextv2_tiny` | `stages.1.blocks.0`, `stages.1.downsample` | [ConvNeXt V2][paper-convnextv2] |
| `deit3_base_patch16_224` | `blocks.0` | [DeiT III][paper-deit3] |
| `deit_base_distilled_patch16_224` | `blocks.0` | [DeiT][paper-deit] |
| `deit_small_patch16_224` | `blocks.0` | [DeiT][paper-deit] |
| `deit_tiny_patch16_224` | `blocks.0` | [DeiT][paper-deit] |
| `densenet121` | `features.denseblock1`, `features.transition1` | [DenseNet][paper-densenet] |
| `densenet169` | `features.denseblock1`, `features.transition1` | [DenseNet][paper-densenet] |
| `densenet201` | `features.denseblock1`, `features.transition1` | [DenseNet][paper-densenet] |
| `edgenext_xx_small` | `stages.1.blocks.1`, `stages.1.blocks.0` | [EdgeNeXt][paper-edgenext] |
| `efficientformer_l1` | `stages.3.blocks.4`, `stages.1.blocks.0` | [EfficientFormer][paper-efficientformer] |
| `efficientformerv2_s0` | `stages.3.blocks.2`, `stages.1.blocks.0`, `stages.3.downsample` | [EfficientFormerV2][paper-efficientformerv2] |
| `efficientnet_b0` | `blocks.2.0`, `blocks.0.0`, `blocks.2.1` | [EfficientNet][paper-efficientnet] |
| `efficientnet_b1` | `blocks.2.0`, `blocks.0.0`, `blocks.2.1` | [EfficientNet][paper-efficientnet] |
| `efficientnet_b2` | `blocks.2.0`, `blocks.0.0`, `blocks.2.1` | [EfficientNet][paper-efficientnet] |
| `efficientnet_b3` | `blocks.2.0`, `blocks.0.0`, `blocks.2.1` | [EfficientNet][paper-efficientnet] |
| `efficientnet_b4` | `blocks.2.0`, `blocks.0.0`, `blocks.2.1` | [EfficientNet][paper-efficientnet] |
| `efficientnet_b5` | `blocks.2.0`, `blocks.0.0`, `blocks.2.1` | [EfficientNet][paper-efficientnet] |
| `efficientnet_b6` | `blocks.2.0`, `blocks.0.0`, `blocks.2.1` | [EfficientNet][paper-efficientnet] |
| `efficientnet_b7` | `blocks.2.0`, `blocks.0.0`, `blocks.2.1` | [EfficientNet][paper-efficientnet] |
| `efficientnetv2_rw_s` | `blocks.2.0`, `blocks.2.1`, `blocks.3.0`, `blocks.3.1` | [EfficientNetV2][paper-efficientnetv2] |
| `eva02_small_patch14_224` | `blocks.0` | [EVA-02][paper-eva-02] |
| `eva02_tiny_patch14_224` | `blocks.0` | [EVA-02][paper-eva-02] |
| `fastvit_sa12` | `stages.3.blocks.0`, `stages.1.blocks.0`, `stages.1.downsample` | [FastViT][paper-fastvit] |
| `fastvit_t8` | `stages.1.blocks.0`, `stages.1.downsample` | [FastViT][paper-fastvit] |
| `ghostnet_100` | `blocks.2.0`, `blocks.1.0`, `blocks.3.0` | [GhostNet][paper-ghostnet] |
| `ghostnetv2_100` | `blocks.2.0`, `blocks.0.0`, `blocks.1.0`, `blocks.3.0` | [GhostNetV2][paper-ghostnetv2] |
| `inception_resnet_v2` | `repeat.0`, `mixed_6a`, `repeat_1.0`, `mixed_7a`, `repeat_2.0`, `block8` | [Inception-ResNet v2][paper-inception-resnet-v2] |
| `inception_v3` | `Mixed_5b`, `Mixed_6a`, `Mixed_6b`, `Mixed_7a`, `Mixed_7b` | [Inception v3][paper-inception-v3] |
| `lcnet_100` | `blocks.2.0`, `blocks.2.1`, `blocks.5.0` | [PP-LCNet][paper-pp-lcnet] |
| `levit_128` | `stages.1.blocks.0`, `stages.1.downsample` | [LeViT][paper-levit] |
| `maxvit_tiny_tf_224` | `stages.0.blocks.0`, `stages.0.blocks.1` | [MaxViT][paper-maxvit] |
| `mixer_s16_224` | `blocks.0` | [MLP-Mixer][paper-mlp-mixer] |
| `mobilenetv2_100` | `blocks.2.0`, `blocks.0.0`, `blocks.2.1` | [MobileNetV2][paper-mobilenetv2] |
| `mobilenetv2_140` | `blocks.2.0`, `blocks.0.0`, `blocks.2.1` | [MobileNetV2][paper-mobilenetv2] |
| `mobilenetv3_large_100` | `blocks.2.0`, `blocks.0.0`, `blocks.1.0`, `blocks.1.1`, `blocks.2.1` | [MobileNetV3][paper-mobilenetv3] |
| `mobilenetv3_small_100` | `blocks.2.0`, `blocks.0.0`, `blocks.1.0`, `blocks.1.1`, `blocks.2.1` | [MobileNetV3][paper-mobilenetv3] |
| `mobilenetv4_conv_medium` | `blocks.2.0`, `blocks.0.0`, `blocks.2.1` | [MobileNetV4][paper-mobilenetv4] |
| `mobilenetv4_conv_small` | `blocks.2.0`, `blocks.0.0`, `blocks.2.1` | [MobileNetV4][paper-mobilenetv4] |
| `mobilenetv4_hybrid_medium` | `blocks.2.4`, `blocks.0.0`, `blocks.2.0`, `blocks.2.1`, `blocks.2.2`, `blocks.2.7`, `blocks.3.8` | [MobileNetV4][paper-mobilenetv4] |
| `mobileone_s0` | `stages.1.0`, `stages.1.1`, `stages.1.2`, `stages.1.3` | [MobileOne][paper-mobileone] |
| `mobileone_s0@reparameterized` | `stages.1.0`, `stages.1.1`, `stages.1.2` | [MobileOne][paper-mobileone] |
| `mobileone_s1` | `stages.1.0`, `stages.1.1`, `stages.1.2`, `stages.1.3` | [MobileOne][paper-mobileone] |
| `mobileone_s2` | `stages.1.0`, `stages.1.1`, `stages.1.2`, `stages.1.3` | [MobileOne][paper-mobileone] |
| `mobileone_s3` | `stages.1.0`, `stages.1.1`, `stages.1.2`, `stages.1.3` | [MobileOne][paper-mobileone] |
| `mobileone_s4` | `stages.1.0`, `stages.1.1`, `stages.1.2`, `stages.1.3`, `stages.3.0`, `stages.3.1` | [MobileOne][paper-mobileone] |
| `mobilevit_s` | `stages.2.1`, `stages.1.0`, `stages.1.1` | [MobileViT][paper-mobilevit] |
| `mobilevit_xxs` | `stages.2.1`, `stages.1.0`, `stages.1.1` | [MobileViT][paper-mobilevit] |
| `mobilevitv2_100` | `stages.2.1`, `stages.1.0`, `stages.1.1` | [MobileViTv2][paper-mobilevitv2] |
| `pvt_v2_b0` | `stages.1.blocks.0`, `stages.3.blocks.0` | [PVT v2][paper-pvt-v2] |
| `pvt_v2_b2` | `stages.1.blocks.0`, `stages.3.blocks.0` | [PVT v2][paper-pvt-v2] |
| `regnetx_002` | `s2.b1`, `s3.b2` | [Designing Network Design Spaces][paper-regnet] |
| `regnety_016` | `s2.b1`, `s2.b2` | [Designing Network Design Spaces][paper-regnet] |
| `repvgg_a0` | `stages.1.0`, `stages.1.1` | [RepVGG][paper-repvgg] |
| `repvgg_b0` | `stages.1.0`, `stages.1.1` | [RepVGG][paper-repvgg] |
| `repvit_m0_9` | `stages.1.blocks.0`, `stages.1.downsample` | [RepViT][paper-repvit] |
| `repvit_m1_0` | `stages.1.blocks.0`, `stages.1.downsample` | [RepViT][paper-repvit] |
| `resnet101` | `layer2.0`, `layer1.0`, `layer2.1` | [ResNet][paper-resnet] |
| `resnet152` | `layer2.0`, `layer1.0`, `layer2.1` | [ResNet][paper-resnet] |
| `resnet18` | `layer2.0`, `layer2.1` | [ResNet][paper-resnet] |
| `resnet18d` | `layer2.0`, `layer2.1` | [Bag of Tricks (ResNet-D)][paper-resnet-d] |
| `resnet34` | `layer2.0`, `layer2.1` | [ResNet][paper-resnet] |
| `resnet50` | `layer2.0`, `layer1.0`, `layer2.1` | [ResNet][paper-resnet] |
| `resnet50d` | `layer2.0`, `layer1.0`, `layer2.1` | [Bag of Tricks (ResNet-D)][paper-resnet-d] |
| `resnext101_32x8d` | `layer2.0`, `layer1.0`, `layer2.1` | [ResNeXt][paper-resnext] |
| `resnext50_32x4d` | `layer2.0`, `layer1.0`, `layer2.1` | [ResNeXt][paper-resnext] |
| `sequencer2d_s` | `stages.1.blocks.0`, `stages.1.downsample` | [Sequencer][paper-sequencer] |
| `seresnet50` | `layer2.0`, `layer1.0`, `layer2.1` | [Squeeze-and-Excitation Networks][paper-senet] |
| `swin_base_patch4_window12_384` | `layers.0.blocks.1`, `layers.0.blocks.0`, `layers.1.downsample` | [Swin Transformer][paper-swin] |
| `swin_base_patch4_window7_224` | `layers.0.blocks.1`, `layers.0.blocks.0`, `layers.1.downsample` | [Swin Transformer][paper-swin] |
| `swin_small_patch4_window7_224` | `layers.0.blocks.1`, `layers.0.blocks.0`, `layers.1.downsample` | [Swin Transformer][paper-swin] |
| `swin_tiny_patch4_window7_224` | `layers.0.blocks.1`, `layers.0.blocks.0`, `layers.1.downsample` | [Swin Transformer][paper-swin] |
| `swinv2_base_window12_192` | `layers.0.blocks.1`, `layers.0.blocks.0`, `layers.1.downsample` | [Swin Transformer V2][paper-swinv2] |
| `swinv2_tiny_window8_256` | `layers.0.blocks.1`, `layers.0.blocks.0`, `layers.1.downsample` | [Swin Transformer V2][paper-swinv2] |
| `tf_efficientnetv2_m` | `blocks.2.0`, `blocks.2.1`, `blocks.3.0`, `blocks.3.1` | [EfficientNetV2][paper-efficientnetv2] |
| `tiny_vit_5m_224` | `stages.1.blocks.0`, `stages.0.blocks.0`, `stages.1.downsample` | [TinyViT][paper-tinyvit] |
| `twins_svt_small` | `blocks.0.0`, `blocks.0.1` | [Twins][paper-twins] |
| `vgg11` | `features.0`, `features.2`, `pre_logits` | [VGG][paper-vgg] |
| `vgg16` | `features.0`, `features.4`, `pre_logits` | [VGG][paper-vgg] |
| `vgg19_bn` | `features.0`, `features.6`, `pre_logits` | [VGG][paper-vgg] |
| `vit_base_patch14_dinov2` | `blocks.0` | [DINOv2][paper-dinov2] |
| `vit_base_patch16_224` | `blocks.0` | [Vision Transformer (ViT)][paper-vit] |
| `vit_base_patch16_384` | `blocks.0` | [Vision Transformer (ViT)][paper-vit] |
| `vit_base_patch16_clip_224` | `blocks.0` | [CLIP][paper-clip] |
| `vit_base_patch16_siglip_224` | `blocks.0` | [SigLIP][paper-siglip] |
| `vit_base_patch32_224` | `blocks.0` | [Vision Transformer (ViT)][paper-vit] |
| `vit_large_patch16_224` | `blocks.0` | [Vision Transformer (ViT)][paper-vit] |
| `vit_small_patch14_dinov2` | `blocks.0` | [DINOv2][paper-dinov2] |
| `vit_small_patch16_224` | `blocks.0` | [Vision Transformer (ViT)][paper-vit] |
| `vit_tiny_patch16_224` | `blocks.0` | [Vision Transformer (ViT)][paper-vit] |
| `wide_resnet50_2` | `layer2.0`, `layer1.0`, `layer2.1` | [Wide Residual Networks][paper-wide-resnet] |
| `xception41` | `blocks.1`, `blocks.3` | [Aligned Xception (DeepLabv3+)][paper-aligned-xception] |
| `xception65` | `blocks.1`, `blocks.3` | [Aligned Xception (DeepLabv3+)][paper-aligned-xception] |
| `xcit_tiny_12_p16_224` | `blocks.0`, `cls_attn_blocks.0` | [XCiT][paper-xcit] |

[paper-aligned-xception]: https://arxiv.org/abs/1802.02611 "Encoder-Decoder with Atrous Separable Convolution for Semantic Image Segmentation"
[paper-beit]: https://arxiv.org/abs/2106.08254 "BEiT: BERT Pre-Training of Image Transformers"
[paper-beitv2]: https://arxiv.org/abs/2208.06366 "BEiT v2: Masked Image Modeling with Vector-Quantized Visual Tokenizers"
[paper-cait]: https://arxiv.org/abs/2103.17239 "Going deeper with Image Transformers"
[paper-clip]: https://arxiv.org/abs/2103.00020 "Learning Transferable Visual Models From Natural Language Supervision"
[paper-coat]: https://arxiv.org/abs/2104.06399 "Co-Scale Conv-Attentional Image Transformers"
[paper-coatnet]: https://arxiv.org/abs/2106.04803 "CoAtNet: Marrying Convolution and Attention for All Data Sizes"
[paper-convnext]: https://arxiv.org/abs/2201.03545 "A ConvNet for the 2020s"
[paper-convnextv2]: https://arxiv.org/abs/2301.00808 "ConvNeXt V2: Co-designing and Scaling ConvNets with Masked Autoencoders"
[paper-deit]: https://arxiv.org/abs/2012.12877 "Training data-efficient image transformers & distillation through attention"
[paper-deit3]: https://arxiv.org/abs/2204.07118 "DeiT III: Revenge of the ViT"
[paper-densenet]: https://arxiv.org/abs/1608.06993 "Densely Connected Convolutional Networks"
[paper-dinov2]: https://arxiv.org/abs/2304.07193 "DINOv2: Learning Robust Visual Features without Supervision"
[paper-edgenext]: https://arxiv.org/abs/2206.10589 "EdgeNeXt: Efficiently Amalgamated CNN-Transformer Architecture for Mobile Vision Applications"
[paper-efficientformer]: https://arxiv.org/abs/2206.01191 "EfficientFormer: Vision Transformers at MobileNet Speed"
[paper-efficientformerv2]: https://arxiv.org/abs/2212.08059 "Rethinking Vision Transformers for MobileNet Size and Speed"
[paper-efficientnet]: https://arxiv.org/abs/1905.11946 "EfficientNet: Rethinking Model Scaling for Convolutional Neural Networks"
[paper-efficientnetv2]: https://arxiv.org/abs/2104.00298 "EfficientNetV2: Smaller Models and Faster Training"
[paper-eva-02]: https://arxiv.org/abs/2303.11331 "EVA-02: A Visual Representation for Neon Genesis"
[paper-fastvit]: https://arxiv.org/abs/2303.14189 "FastViT: A Fast Hybrid Vision Transformer using Structural Reparameterization"
[paper-ghostnet]: https://arxiv.org/abs/1911.11907 "GhostNet: More Features from Cheap Operations"
[paper-ghostnetv2]: https://arxiv.org/abs/2211.12905 "GhostNetV2: Enhance Cheap Operation with Long-Range Attention"
[paper-inception-resnet-v2]: https://arxiv.org/abs/1602.07261 "Inception-v4, Inception-ResNet and the Impact of Residual Connections on Learning"
[paper-inception-v3]: https://arxiv.org/abs/1512.00567 "Rethinking the Inception Architecture for Computer Vision"
[paper-levit]: https://arxiv.org/abs/2104.01136 "LeViT: a Vision Transformer in ConvNet's Clothing for Faster Inference"
[paper-maxvit]: https://arxiv.org/abs/2204.01697 "MaxViT: Multi-Axis Vision Transformer"
[paper-mlp-mixer]: https://arxiv.org/abs/2105.01601 "MLP-Mixer: An all-MLP Architecture for Vision"
[paper-mobilenetv2]: https://arxiv.org/abs/1801.04381 "MobileNetV2: Inverted Residuals and Linear Bottlenecks"
[paper-mobilenetv3]: https://arxiv.org/abs/1905.02244 "Searching for MobileNetV3"
[paper-mobilenetv4]: https://arxiv.org/abs/2404.10518 "MobileNetV4 -- Universal Models for the Mobile Ecosystem"
[paper-mobileone]: https://arxiv.org/abs/2206.04040 "MobileOne: An Improved One millisecond Mobile Backbone"
[paper-mobilevit]: https://arxiv.org/abs/2110.02178 "MobileViT: Light-weight, General-purpose, and Mobile-friendly Vision Transformer"
[paper-mobilevitv2]: https://arxiv.org/abs/2206.02680 "Separable Self-attention for Mobile Vision Transformers"
[paper-pp-lcnet]: https://arxiv.org/abs/2109.15099 "PP-LCNet: A Lightweight CPU Convolutional Neural Network"
[paper-pvt-v2]: https://arxiv.org/abs/2106.13797 "PVT v2: Improved Baselines with Pyramid Vision Transformer"
[paper-regnet]: https://arxiv.org/abs/2003.13678 "Designing Network Design Spaces"
[paper-repvgg]: https://arxiv.org/abs/2101.03697 "RepVGG: Making VGG-style ConvNets Great Again"
[paper-repvit]: https://arxiv.org/abs/2307.09283 "RepViT: Revisiting Mobile CNN From ViT Perspective"
[paper-resnet]: https://arxiv.org/abs/1512.03385 "Deep Residual Learning for Image Recognition"
[paper-resnet-d]: https://arxiv.org/abs/1812.01187 "Bag of Tricks for Image Classification with Convolutional Neural Networks"
[paper-resnext]: https://arxiv.org/abs/1611.05431 "Aggregated Residual Transformations for Deep Neural Networks"
[paper-senet]: https://arxiv.org/abs/1709.01507 "Squeeze-and-Excitation Networks"
[paper-sequencer]: https://arxiv.org/abs/2205.01972 "Sequencer: Deep LSTM for Image Classification"
[paper-siglip]: https://arxiv.org/abs/2303.15343 "Sigmoid Loss for Language Image Pre-Training"
[paper-swin]: https://arxiv.org/abs/2103.14030 "Swin Transformer: Hierarchical Vision Transformer using Shifted Windows"
[paper-swinv2]: https://arxiv.org/abs/2111.09883 "Swin Transformer V2: Scaling Up Capacity and Resolution"
[paper-tinyvit]: https://arxiv.org/abs/2207.10666 "TinyViT: Fast Pretraining Distillation for Small Vision Transformers"
[paper-twins]: https://arxiv.org/abs/2104.13840 "Twins: Revisiting the Design of Spatial Attention in Vision Transformers"
[paper-vgg]: https://arxiv.org/abs/1409.1556 "Very Deep Convolutional Networks for Large-Scale Image Recognition"
[paper-vit]: https://arxiv.org/abs/2010.11929 "An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale"
[paper-wide-resnet]: https://arxiv.org/abs/1605.07146 "Wide Residual Networks"
[paper-xcit]: https://arxiv.org/abs/2106.09681 "XCiT: Cross-Covariance Image Transformers"
