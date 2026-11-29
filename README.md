# ujxl

libjxlを呼び出さず、JPEG XL codestreamを直接生成するRustエンコーダーです。rav1eと同じく、仕様準拠・メモリ安全・測定可能な速度/圧縮率トレードオフを持つ独立実装を目標にしています。

現時点の実装は8-bit可逆Modularに集中しています。Gray、Gray+Alpha、RGB、RGBA、任意stride、256×256グループ並列化に対応し、bare codestreamを出力します。VarDCT非可逆、16-bit/HDR、アニメーション、JPEG再圧縮、ICC/metadata、コンテナboxは未実装です。

## 使い方

```sh
cargo build --release
target/release/ujxl input.ppm output.jxl
target/release/ujxl --effort 2 --threads 4 input.pam output.jxl
```

CLI入力は8-bit binary PGM (`P5`)、PPM (`P6`)、PAM (`P7`)です。ライブラリAPIは生のinterleaved pixel sliceを受け取ります。

```rust
use ujxl::{Effort, Encoder, EncoderConfig, PixelFormat};

let encoder = Encoder::new(EncoderConfig {
    threads: None,
    effort: Effort::Fastest,
});
let codestream = encoder.encode_tightly_packed(
    &rgb_pixels,
    width,
    height,
    PixelFormat::Rgb8,
)?;
# Ok::<(), ujxl::Error>(())
```

Effort 1 (`Fastest`) は静的entropy modelによる1-pass経路、Effort 2 (`Balanced`) は各グループをsamplingしてprefix codeを画像に適応させます。

## 実装済みの符号化経路

- JPEG XL image/frame headerとTOCの直接bit packing
- Modular global treeとglobal histogram
- lossless YCoCg-R reversible color transform
- gradient predictorと符号付きresidual mapping
- zero-run LZ77
- canonical prefix code生成（長さ制約付き最適化）
- 256×256 AC groupのRayon並列化
- safe portable SIMDによる8-pixel predictorと連続slice load
- x86/x86-64で実行時検出されるAVX2 row kernel
- residual lookup tableと8-symbol/64-bit prefix packing
- 境界検査を除いたinterleaved→planar色変換と一時配列なしのentropy lookup/packing
- alphaを含む1–4 channel

`unsafe` はarchitecture intrinsicを扱う`src/simd`だけに隔離し、AVX2の実行時検出、slice境界、portable kernelとのbit一致をテストしています。それ以外のプロジェクトコードでは禁止しています。依存ライブラリはRayonとportable SIMD用の`wide`だけで、libjxlやC ABIへの依存はありません。

## 検証

```sh
cargo test
cargo clippy --all-targets --all-features -- -D warnings
cargo test --no-default-features
```

libjxl decoder（FFmpeg経由）とのround-tripでGray/GrayA/RGB/RGBA、単一/複数group、noise画像の画素完全一致を確認しています。測定方法と現状の比較は[docs/performance.md](docs/performance.md)を参照してください。

bitstream構成とfast-lossless entropy modelはBSD-3-Clauseのlibjxl reference implementationを一次資料としてRustへ再実装しています。ライセンス表示は[LICENSE](LICENSE)に含めています。

## 次のマイルストーン

1. NEON kernelとSIMD tokenization/Huffman packingでlibjxl専用fast-losslessのthroughputを超える
2. palette/squeeze/RCT探索と学習treeで可逆圧縮率を上げる
3. 10–16 bit、float、extra channel、streaming出力
4. XYB、adaptive quantization、VarDCT、perceptual rate control
5. animation、JPEG reconstruction、container/metadata
