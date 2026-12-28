# First CPU smoke results

28 December 2026. Both Q4 and Q8 returned finite, normalized 768-value embeddings for all 14 regular requests. The separate 8,192-token request remains unverified.

We used a Ryzen 7 5700U, Linux x86-64, Rust 1.100.1, FFmpeg 6.1.1 and the native ONNX Runtime 1.32.0 CPU library. Each session used four threads with spinning disabled. We ran one grade at a time. See [runner commands](onnx.md) and [verified model hashes](../benchmarks/onnx.sha256).

## Observations

The token counts agreed across both grades. The times below are single end-to-end observations from a debug build, including media processing. We ran Q4 before Q8, without a warmup or controlled system load. Don't use these numbers to rank formats or claim a speedup.

| Request | Tokens | Q4 ms | Q8 ms |
| --- | ---: | ---: | ---: |
| all | 820 | 13485 | 17695 |
| code | 16 | 34 | 202 |
| image | 268 | 4795 | 6001 |
| long-video | 1954 | 37228 | 43582 |
| mixed | 280 | 5736 | 6078 |
| page | 270 | 5676 | 6125 |
| passage | 840 | 1630 | 1657 |
| sound | 304 | 1490 | 1792 |
| source | 22 | 51 | 195 |
| speech | 53 | 319 | 774 |
| text-bn | 16 | 46 | 199 |
| text-en | 16 | 40 | 191 |
| video | 490 | 9100 | 10333 |
| video-audio | 541 | 8989 | 11018 |

The combined request used 266 image rows, 49 audio rows and 480 video rows. Each row held 512 values. Four video frames had timestamps of 0, 0.5, 1 and 1.5 seconds. Video processing used the vision encoder one frame at a time.

For each grade we ran the four listed pairs through the backbone in both orders. The lowest dot product against the corresponding single result was 0.99999935 for Q4 and 0.99999885 for Q8. This checks padding and input alignment. No held-out retrieval scores were measured.

After this run we changed the decoder to retain only selected RGB frames, recorded timestamps and added a check for a batch dot product below or equal to 0.999. The selected frames matched full decodes byte for byte. The final runner repeated the combined request on both grades. The Q4 vector matched the earlier single run exactly.

## Memory limit

The Q4 image and text case at 8,192 tokens hit a 6,000,000 KiB virtual memory limit. The failing full attention layer requested another 1 GiB buffer. Disabling arena reuse and dropping the media sessions still left a high peak. A guarded retry reached about 5.8 GiB resident and stopped when swap activity resumed. We left Q8 at this length untested on this host. The runner rejects inputs over the context limit. We didn't shorten the test.

## Reproduction notes

The ONNX Runtime library SHA-256 was `6c1585d1bbf45b0712ea4a21b705c5fcb4ba04ff2e30f1fbf81a49faf658638f`. The fixtures were generated with [suite version 1](suite.md). These are the hashes from this run. Fonts and media container metadata can vary on other machines.

```text
3cf6829a9b2b4dd904f55771cfb08ac53b256e67a78db88aff1c296e1721e005  chart.png
0d52f1d7f04af2ea13eca11acf6dd2b94a72649c4767c4fb42c2d32efc4bd9f5  long.mkv
abbb9a9a9057beb220057be7e31683bf74b839a5e9acac3bb9d4bfbf866c2c6f  noise.wav
aaf15de266726cec7869389f789755fddc4286115da6c529fa34ba659047b3f9  page.png
26c5dbae25fa339d64cace6dbe662ee935a4d5608d17be80678b34f540916fc4  requests.json
2f38ec8021f9c143e8fdde17655503e5ede03d54f53c1f2ac90d835b650c0f9e  short.mkv
861287dede55cecb1baa200ab9b4eaaeea7276f5b76f2ec99af2295c0eab6f8e  speech.wav
```
