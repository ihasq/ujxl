# Architecture

```text
interleaved pixels
       │
       ├── optional group sampling ──> constrained prefix-code optimizer
       │
       └── 256×256 groups (parallel)
              │
              ├── YCoCg-R / channel split
              ├── gradient prediction (8 pixels per SIMD batch)
              ├── signed residual tokens + zero-run LZ77
              └── per-channel prefix-coded bit fragments
                                      │
image metadata + frame header + TOC ──┴──> byte-aligned JXL codestream
```

Bitstream生成、entropy model、pixel処理を分けています。

- `bit_writer.rs`: LSB-first writerとfragment連結
- `entropy.rs`: hybrid uint、length-limited canonical prefix code、LZ77 code、residual lookup
- `lossless.rs`: public API、header/TOC、group scheduling、transform/predictor
- `simd/`: runtime-dispatched architecture kernel（現在AVX2、portable fallbackあり）
- `bin/ujxl.rs`: Netpbm CLIのみ。codec本体はI/O非依存

各groupは独立したbit fragmentとして生成され、サイズ確定後にTOCを書きます。このため現在はbuffered outputです。将来のstreaming modeではAC groupを先にseekable sinkへ出し、header/TOCを後から埋める設計に拡張できます。

性能上の重要な不変条件は、group間に共有可変状態を置かないこと、pixel hot loopでallocationしないこと、channel fragmentの連結時に再entropy-codeしないことです。

Predictorは8 pixelを一度に処理します。通常chunkでは`current`、`previous`の連続sliceを直接SIMD loadし、行頭だけ境界値を組み立てます。interleaved入力の色変換はchannel sliceとpixel chunkのzip走査で行い、hot loopの境界検査と`step * x`のアドレス計算を避けます。x86/x86-64ではgroupごとに一度AVX2を実行時検出し、row単位で専用kernelへdispatchします。未対応CPUは同一出力のportable kernelへ戻ります。entropy側では0–1023の全residualを事前token化し、中間配列を作らずlookup結果を最大8 symbolずつ64-bit carry bufferへ書き込みます。
