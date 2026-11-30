| T | Tokenizer | Tokens generated | Latency per chunk (batch 1) | Decode 1,000 test splines (batch 250) | Training, 10,000 steps | Seeds |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 25 | 256-bin per step | 25 | 16.4 ms | 0.5 s | 2.9 min | 3 |
| 25 | DCT, no BPE | 25 | 16.5 ms | 0.5 s | 2.7 min | 3 |
| 25 | FAST (DCT + BPE) | 7 | 5.3 ms | 0.4 s | 2.3 min | 3 |
| 50 | 256-bin per step | 50 | 32.3 ms | 1.2 s | 4.8 min | 3 |
| 50 | DCT, no BPE | 50 | 32.2 ms | 1.1 s | 4.8 min | 3 |
| 50 | FAST (DCT + BPE) | 7 | 5.3 ms | 0.3 s | 2.6 min | 3 |
| 100 | 256-bin per step | 100 | 63.8 ms | 2.2 s | 9.0 min | 3 |
| 100 | DCT, no BPE | 100 | 63.9 ms | 2.5 s | 9.1 min | 3 |
| 100 | FAST (DCT + BPE) | 8 | 5.9 ms | 0.3 s | 2.3 min | 3 |
| 200 | 256-bin per step | 200 | 128.0 ms | 7.0 s | 23.2 min | 3 |
| 200 | DCT, no BPE | 200 | 128.3 ms | 6.9 s | 21.6 min | 3 |
| 200 | FAST (DCT + BPE) | 9 | 6.5 ms | 0.4 s | 2.6 min | 3 |
| 400 | 256-bin per step | 400 | 259.0 ms | 21.9 s | 61.6 min | 1 |
| 400 | DCT, no BPE | 400 | 260.3 ms | 25.4 s | 57.0 min | 1 |
| 400 | FAST (DCT + BPE) | 11 | 7.8 ms | 0.5 s | 2.6 min | 1 |
| 800 | 256-bin per step | 800 | 533.8 ms | 123.7 s | 188.0 min | 1 |
| 800 | DCT, no BPE | 800 | 535.4 ms | 114.1 s | 190.1 min | 1 |
| 800 | FAST (DCT + BPE) | 14 | 9.7 ms | 0.5 s | 3.1 min | 1 |
