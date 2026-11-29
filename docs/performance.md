# Performance baseline

このファイルは勝っている比較だけを選ばず、一般libjxl encoderと専用fast-losslessの両方を基準にします。数値は開発時点のbaselineで、継続的な回帰判定用です。

## 環境

- Intel N100、4 cores、6 MiB L3
- Linux x86-64
- Rust 1.96.1、release profile (`thin` LTO, 1 codegen unit)
- FFmpeg 8.1.3 + libjxl
- 4096×4096 RGB24、FFmpeg `testsrc2`、可逆

入力生成:

```sh
ffmpeg -hide_banner -loglevel error \
  -f lavfi -i testsrc2=size=4096x4096:rate=1 \
  -frames:v 1 -pix_fmt rgb24 /tmp/ujxl-bench.ppm
```

## 2026-11-29 baseline

| Encoder | Setting | Throughput / time | Bytes |
|---|---:|---:|---:|
| ujxl AVX2 | effort 1、30-run average | 343 MP/s | 1,387,598 |
| ujxl AVX2 | effort 2、30-run average | 294 MP/s | 1,261,742 |
| libjxl standalone fast-lossless | effort 2, 5-run average | 640 MP/s | 1,281,009 |
| FFmpeg/libjxl general encoder | effort 1 | 1.25 s wall | 1,200,868 |
| FFmpeg/libjxl general encoder | effort 7 | 6.89 s wall | 911,182 |

CPUの動的周波数により単発値の振れが大きいため、CLIの`--repeat`で同一process内の平均を取れます。

初期の同じ入力での測定ではeffort 1が192 MP/s、effort 2が157 MP/sでした。8-symbol prefix packing、residual lookup、連続SIMD slice loadで246/197 MP/s、AVX2 runtime-dispatched row kernelで302/237 MP/sまで改善しました。さらに色変換を境界検査のないchunk/zip走査へ変更し、entropy lookupとpacking間の一時配列を除去して343/294 MP/sへ改善しました。初期値比で約79%と87%の向上です。すべて同一bitstreamです。

直列実行のstage計測では、変更前の125.5 ms中、YCoCg-R変換とplanar行生成が44.8 ms、予測とentropy packingが72.0 msを占めていました。最終版の同条件30-run平均はeffort 1で119.8→97.3 ms（140.0→172.4 MP/s）、effort 2で160.0→113.0 ms（104.9→148.5 MP/s）です。4-threadではそれぞれ278.9→343.4 MP/s、221.7→293.6 MP/sでした。

```sh
target/release/ujxl --repeat 5 --effort 1 \
  /tmp/ujxl-bench.ppm /tmp/ujxl-e1.jxl
target/release/ujxl --repeat 5 --effort 2 \
  /tmp/ujxl-bench.ppm /tmp/ujxl-e2.jxl

/usr/bin/time -f '%e s, %M KiB' \
  ffmpeg -hide_banner -loglevel error -y \
  -i /tmp/ujxl-bench.ppm -frames:v 1 -c:v libjxl \
  -distance 0 -modular 1 -effort 1 /tmp/libjxl-e1.jxl
```

### 読み方

ujxlは一般libjxl effort 1より大幅に低遅延ですが、その出力は大きくなります。effort 2はこの画像ではlibjxl専用fast-losslessより1.5%小さい一方、throughputはまだ及びません。したがって、現段階で「全軸でlibjxlを上回った」とはしていません。次の明確な性能ゲートは、同じ出力サイズ帯で専用fast-losslessの640 MP/sを超えることです。

別の1024×1024 high-entropy入力では、ujxl effort 2とlibjxl fast-losslessがともに1,172,191 bytesになりました。このケースでは色変換よりentropy packingの比率が高く、1-threadの同一process比較で変更前53.0 MP/sから73.2 MP/sへ改善しました。libjxl fast-losslessの過去baselineは163 MP/sであり、SIMD entropy packingが残る主要差分です。

## Conformance check

以下の形でdecode後のhashを比較します。

```sh
ffmpeg -hide_banner -loglevel error -i output.jxl \
  -frames:v 1 -pix_fmt rgb24 -f rawvideo /tmp/decoded.rgb
ffmpeg -hide_banner -loglevel error -i input.ppm \
  -frames:v 1 -pix_fmt rgb24 -f rawvideo /tmp/original.rgb
sha256sum /tmp/original.rgb /tmp/decoded.rgb
```
